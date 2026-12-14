// sts_vecenv: vectorized Slay the Spire (sts_lightspeed) environment for high-throughput self-play (P0, 2026-12-10).
//
// One VecEnv owns N independent games (Ironclad). step() replicates gym_sts_lightspeed StsEnv.step exactly (same action
// enumeration and index semantics, so action sequences replay identically in both). encode() writes an HONEST entity-token
// view of every game straight into caller-provided numpy buffers:
//   tokens : type (int8), id (int16, shared vocab), sub (int16, shared vocab), 32 float features, mask
//   actions: type (int16), sub (int16), ptr0/ptr1 (int16 token index or -1), 4 float features, mask
// Honest: no RNG state, no seed, draw pile as a sorted multiset, no future encounters/events/relic pools. The current monster
// move id (moveHistory[0]) is included, as in the existing obs1200 baseline.
// No sim classes are exposed to Python (avoids pybind11 type clashes with the `slaythespire` module).
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cmath>
#include <array>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>
#include "sim/ConsoleSimulator.h"
#include "sim/SimHelpers.h"
#include "game/Game.h"
#include "game/GameContext.h"
#include "game/Map.h"
#include "game/Neow.h"
#include "combat/BattleContext.h"
#include "combat/Player.h"
#include "combat/MonsterGroup.h"
#include "combat/Monster.h"
#include "combat/InputState.h"
#include "sim/search/Action.h"
#include "sim/search/GameAction.h"

namespace py = pybind11;
using namespace sts;

#include "det.inc"   // sts::honest::{splitmix64, reseed, copyGame, determinizeGame, determinizeBattle} (copied verbatim)

namespace vec {

constexpr int T = 200, F = 32, A = 128, AF = 4;
// shared vocabulary offsets
constexpr int CARD_OFF = 0, RELIC_OFF = 384, MON_OFF = 576, MOVE_OFF = 648, POT_OFF = 848, EVENT_OFF = 896,
              STATUS_OFF = 960, ROOM_OFF = 1056, ENC_OFF = 1072, SPECIAL_OFF = 1136, NEOWB_OFF = 1168, NEOWD_OFF = 1200,
              SCREEN_OFF = 1224, SELECT_OFF = 1240, TASK_OFF = 1256, OPT_OFF = 1280, VOCAB = 1296;
enum Special { SP_NONE = 0, SP_GOLD, SP_KEY, SP_REWARD, SP_SHOP, SP_COMBAT, SP_OUT, SP_COLORLESS };
enum TokType { TT_GLOBAL = 0, TT_HAND, TT_DRAW, TT_DISCARD, TT_EXHAUST, TT_DECK, TT_MONSTER, TT_RELIC, TT_POTION,
               TT_PSTATUS, TT_OPT_CARD, TT_OPT_RELIC, TT_OPT_POTION, TT_OPT_MAP, TT_OPT_EVENT, TT_OPT_OTHER,
               TT_SELECT_CARD, NTT };
enum ActType { AT_PLAY = 0, AT_POTION, AT_POTION_DISCARD, AT_END_TURN, AT_SELECT, AT_MULTI_NONE, AT_EVENT,
               AT_REWARD_GOLD, AT_REWARD_CARD, AT_REWARD_RELIC, AT_REWARD_POTION, AT_REWARD_KEY, AT_SKIP,
               AT_BOSS_RELIC, AT_CARD_SELECT, AT_MAP, AT_TREASURE, AT_REST, AT_SHOP_CARD, AT_SHOP_RELIC,
               AT_SHOP_POTION, AT_SHOP_REMOVE, AT_OTHER, NAT };

static int clampv(int off, int v, int width, std::uint64_t &ovf) {
    if (v < 0 || v >= width) { ++ovf; return SPECIAL_OFF + SP_NONE; }
    return off + v;
}

struct Env {
    GameContext gc;
    BattleContext bc;
    bool inCombat = false;
    bool done = true;
    bool stuck = false;     // python env: no legal actions while undecided -> episode ends
    std::uint64_t seed = 0;
    int steps = 0;
    int invalid = 0;
};

struct Snap { GameContext gc; BattleContext bc; bool inCombat = false; };

struct Out {   // row views into the numpy buffers
    std::int8_t *tt; std::int16_t *tid, *tsub; float *tf; std::uint8_t *tm;
    std::int16_t *at, *asub, *ap0, *ap1; float *af; std::uint8_t *am;
    int nt = 0, na = 0; std::uint64_t *ovf;
    int tok(int type, int id, int sub) {
        if (nt >= T) { ++*ovf; return -1; }
        const int k = nt++;
        tt[k] = static_cast<std::int8_t>(type); tid[k] = static_cast<std::int16_t>(id); tsub[k] = static_cast<std::int16_t>(sub);
        tm[k] = 1; std::fill(tf + k * F, tf + (k + 1) * F, 0.f);
        return k;
    }
    float *f(int k) { return tf + k * F; }
    int act(int type, int sub, int p0, int p1) {
        if (na >= A) { ++*ovf; return -1; }
        const int k = na++;
        at[k] = static_cast<std::int16_t>(type); asub[k] = static_cast<std::int16_t>(sub);
        ap0[k] = static_cast<std::int16_t>(p0); ap1[k] = static_cast<std::int16_t>(p1);
        am[k] = 1; std::fill(af + k * AF, af + (k + 1) * AF, 0.f);
        return k;
    }
};

// ---------------- map look-ahead: per node, max/min counts of room types on paths to the boss row ----------------
struct PathStat { float mx[6]; float mn[6]; };
static int roomSlot(Room r) {
    switch (r) {
        case Room::MONSTER: return 0; case Room::ELITE: return 1; case Room::REST: return 2;
        case Room::SHOP: return 3; case Room::EVENT: return 4; case Room::TREASURE: return 5; default: return -1;
    }
}
static PathStat pathStat(const Map &m, int x, int y, std::array<std::array<PathStat, 7>, 15> &memo,
                         std::array<std::array<bool, 7>, 15> &have) {
    if (have[y][x]) return memo[y][x];
    PathStat s{};
    const MapNode &n = m.getNode(x, y);
    bool any = false;
    if (y < 14) {
        for (int e = 0; e < n.edgeCount; ++e) {
            PathStat c = pathStat(m, n.edges[e], y + 1, memo, have);
            for (int i = 0; i < 6; ++i) {
                s.mx[i] = any ? std::max(s.mx[i], c.mx[i]) : c.mx[i];
                s.mn[i] = any ? std::min(s.mn[i], c.mn[i]) : c.mn[i];
            }
            any = true;
        }
    }
    const int sl = roomSlot(n.room);
    if (sl >= 0) { s.mx[sl] += 1; s.mn[sl] += 1; }
    memo[y][x] = s; have[y][x] = true;
    return s;
}

static void cardFeats(float *f, const CardInstance &c) {
    f[0] = c.upgraded; f[1] = c.cost / 3.f; f[2] = c.costForTurn / 3.f; f[3] = c.freeToPlayOnce; f[4] = c.retain;
    f[5] = c.isXCost(); f[6] = c.requiresTarget(); f[7] = c.isEthereal(); f[8] = c.doesExhaust();
    const int ty = static_cast<int>(c.getType());
    if (ty >= 0 && ty < 5) f[9 + ty] = 1.f;
    f[14] = c.specialData / 10.f;
}
static void deckCardFeats(float *f, const Card &c) {
    f[0] = c.upgraded; f[15] = c.misc / 10.f;
}

class VecEnv {
public:
    VecEnv(int n, int ascension, int nthreads) : asc(ascension), nth(std::max(1, nthreads)), envs(n), snaps() {}

    int size() const { return static_cast<int>(envs.size()); }

    void reset(int i, std::uint64_t seed) {
        Env &e = envs.at(i);
        e.gc = GameContext(CharacterClass::IRONCLAD, seed, asc);
        e.bc = BattleContext();
        e.inCombat = false; e.done = false; e.stuck = false; e.seed = seed; e.steps = 0; e.invalid = 0;
    }

    // ---- snapshots for restarts: save(i) -> slot; restore(i, slot, det): copy back, optionally resample hidden info ----
    int save(int i) {
        const Env &e = envs.at(i);
        Snap s{sts::honest::copyGame(e.gc), e.bc, e.inCombat};
        snaps.push_back(std::move(s));
        return static_cast<int>(snaps.size()) - 1;
    }
    void restore(int i, int slot, std::uint64_t det) {
        Env &e = envs.at(i);
        const Snap &s = snaps.at(slot);
        e.gc = sts::honest::copyGame(s.gc); e.bc = s.bc; e.inCombat = s.inCombat;
        e.done = e.gc.outcome != GameOutcome::UNDECIDED; e.stuck = false; e.steps = 0; e.invalid = 0;
        if (det) {
            sts::honest::determinizeGame(e.gc, det);
            if (e.inCombat) sts::honest::determinizeBattle(e.bc, det * 0x9E3779B97F4A7C15ULL + 1ULL);
        }
    }
    std::vector<long long> info(int i) const { const Env &e = envs.at(i); return {(long long)(std::uintptr_t)&e, (long long)(std::uintptr_t)&e.gc, e.done, e.steps, (int)e.gc.screenState, (long long)sizeof(Env)}; }
    void clear_snaps() { snaps.clear(); }
    // copy game i of this VecEnv into slot j of dst (another VecEnv, e.g. search scratch); det != 0 resamples hidden info
    void copy_to(VecEnv &dst, int i, int j, std::uint64_t det) {
        const Env &s = envs.at(i); Env &e = dst.envs.at(j);
        e.gc = sts::honest::copyGame(s.gc); e.bc = s.bc; e.inCombat = s.inCombat;
        e.done = e.gc.outcome != GameOutcome::UNDECIDED; e.stuck = false; e.steps = 0; e.invalid = 0; e.seed = s.seed;
        if (det) {
            sts::honest::determinizeGame(e.gc, det);
            if (e.inCombat) sts::honest::determinizeBattle(e.bc, det * 0x9E3779B97F4A7C15ULL + 1ULL);
        }
    }
    int n_snaps() const { return static_cast<int>(snaps.size()); }

    // ---- one step; identical semantics to StsEnv.step ----
    void step1(int i, int a) {
        Env &e = envs[i];
        if (e.done) return;
        if (e.gc.outcome != GameOutcome::UNDECIDED) { e.done = true; return; }
        if (e.inCombat) {
            auto acts = search::Action::getAllActionsInState(e.bc);
            if (acts.empty()) { e.done = true; e.stuck = true; return; }
            if (a < 0 || a >= static_cast<int>(acts.size())) { a = 0; ++e.invalid; }
            acts[a].execute(e.bc);
            if (e.bc.outcome != Outcome::UNDECIDED) { e.bc.exitBattle(e.gc); e.inCombat = false; }
        } else {
            auto acts = search::GameAction::getAllActionsInState(e.gc);
            if (acts.empty()) { e.done = true; e.stuck = true; return; }
            if (a < 0 || a >= static_cast<int>(acts.size())) { a = 0; ++e.invalid; }
            acts[a].execute(e.gc);
            if (e.gc.screenState == ScreenState::BATTLE) {
                e.bc = BattleContext(); e.bc.init(e.gc); e.inCombat = true;
            }
        }
        ++e.steps;
        if (e.gc.outcome != GameOutcome::UNDECIDED) e.done = true;
    }

    void step(py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> actions) {
        if (actions.size() != size()) throw std::runtime_error("actions size != n");
        const std::int32_t *a = actions.data();
        par([&](int i) { step1(i, a[i]); });
    }

    // ---- state readouts (plain ints) ----
    py::dict state() const {
        const int n = size();
        static const char *names[] = {"floor", "hp", "max_hp", "gold", "act", "outcome", "in_combat", "done", "screen",
                                      "n_legal", "room", "steps", "invalid", "stuck", "y"};
        constexpr int K = 15;
        std::vector<std::vector<std::int32_t>> v(K, std::vector<std::int32_t>(n, 0));
        for (int i = 0; i < n; ++i) {
            const Env &e = envs[i];
            int L = 0;
            if (!e.done && e.gc.outcome == GameOutcome::UNDECIDED)
                L = e.inCombat ? static_cast<int>(search::Action::getAllActionsInState(e.bc).size())
                               : static_cast<int>(search::GameAction::getAllActionsInState(e.gc).size());
            const std::int32_t row[K] = {e.gc.floorNum, e.inCombat ? e.bc.player.curHp : e.gc.curHp, e.gc.maxHp, e.gc.gold,
                e.gc.act, e.gc.outcome == GameOutcome::PLAYER_VICTORY ? 1 : (e.gc.outcome == GameOutcome::PLAYER_LOSS ? 2 : 0),
                e.inCombat, e.done, static_cast<int>(e.gc.screenState), L, static_cast<int>(e.gc.curRoom), e.steps,
                e.invalid, e.stuck, e.gc.curMapNodeY};
            for (int k = 0; k < K; ++k) v[k][i] = row[k];
        }
        py::dict d;
        for (int k = 0; k < K; ++k) { py::array_t<std::int32_t> arr(std::vector<py::ssize_t>{static_cast<py::ssize_t>(n)}, std::vector<py::ssize_t>{static_cast<py::ssize_t>(sizeof(std::int32_t))}); auto *p = arr.mutable_data(); for (int i = 0; i < n; ++i) p[i] = v[k][i]; d[names[k]] = arr; }
        return d;
    }

    // ---- encode all games into the buffers (shapes checked) ----
    std::uint64_t encode(py::array_t<std::int8_t> tt, py::array_t<std::int16_t> tid, py::array_t<std::int16_t> tsub,
                         py::array_t<float> tf, py::array_t<std::uint8_t> tm,
                         py::array_t<std::int16_t> at, py::array_t<std::int16_t> asub, py::array_t<std::int16_t> ap0,
                         py::array_t<std::int16_t> ap1, py::array_t<float> af, py::array_t<std::uint8_t> am) {
        const int n = size();
        auto chk = [&](const py::array &x, std::initializer_list<py::ssize_t> shp, const char *nm) {
            if (!(x.flags() & py::array::c_style) || x.ndim() != static_cast<py::ssize_t>(shp.size()))
                throw std::runtime_error(std::string("bad buffer ") + nm);
            int k = 0; for (auto s : shp) { if (x.shape(k++) != s) throw std::runtime_error(std::string("bad shape ") + nm); }
        };
        chk(tt, {n, T}, "tt"); chk(tid, {n, T}, "tid"); chk(tsub, {n, T}, "tsub"); chk(tf, {n, T, F}, "tf"); chk(tm, {n, T}, "tm");
        chk(at, {n, A}, "at"); chk(asub, {n, A}, "asub"); chk(ap0, {n, A}, "ap0"); chk(ap1, {n, A}, "ap1");
        chk(af, {n, A, AF}, "af"); chk(am, {n, A}, "am");
        auto TT = tt.mutable_data(); auto TI = tid.mutable_data(); auto TS = tsub.mutable_data(); auto TF = tf.mutable_data();
        auto TM = tm.mutable_data(); auto AT = at.mutable_data(); auto AS = asub.mutable_data(); auto A0 = ap0.mutable_data();
        auto A1 = ap1.mutable_data(); auto AFp = af.mutable_data(); auto AM = am.mutable_data();
        std::vector<std::uint64_t> ovf(n, 0);
        {
            py::gil_scoped_release rel;
            par([&](int i) {
                Out o{TT + i * T, TI + i * T, TS + i * T, TF + static_cast<std::size_t>(i) * T * F, TM + i * T,
                      AT + i * A, AS + i * A, A0 + i * A, A1 + i * A, AFp + static_cast<std::size_t>(i) * A * AF, AM + i * A};
                o.ovf = &ovf[i];
                std::fill(o.tm, o.tm + T, 0); std::fill(o.am, o.am + A, 0);
                std::fill(o.tt, o.tt + T, 0); std::fill(o.tid, o.tid + T, 0); std::fill(o.tsub, o.tsub + T, 0);
                std::fill(o.at, o.at + A, 0); std::fill(o.asub, o.asub + A, 0);
                std::fill(o.ap0, o.ap0 + A, -1); std::fill(o.ap1, o.ap1 + A, -1);
                if (!envs[i].done && envs[i].gc.outcome == GameOutcome::UNDECIDED) encode1(envs[i], o);
                for (int q = 0; q < o.nt * F; ++q) {            // guard: uninitialized event fields etc. must not explode
                    float &x = o.tf[q];
                    if (!std::isfinite(x)) x = 0.f; else x = std::min(20.f, std::max(-20.f, x));
                }
                for (int q = 0; q < o.na * AF; ++q) {
                    float &x = o.af[q];
                    if (!std::isfinite(x)) x = 0.f; else x = std::min(20.f, std::max(-20.f, x));
                }
            }, /*release=*/false);
        }
        std::uint64_t tot = 0; for (auto v : ovf) tot += v;
        overflow += tot;
        return tot;
    }

    std::uint64_t overflow = 0;
    static py::dict consts() {
        py::dict d;
        d["T"] = T; d["F"] = F; d["A"] = A; d["AF"] = AF; d["VOCAB"] = VOCAB; d["NTT"] = static_cast<int>(NTT);
        d["NAT"] = static_cast<int>(NAT);
        return d;
    }

private:
    int asc, nth;
    std::vector<Env> envs;
    std::vector<Snap> snaps;

    template <class Fn> void par(Fn fn, bool release = true) {
        const int n = size();
        auto run = [&]() {
            if (nth <= 1 || n < 2 * nth) { for (int i = 0; i < n; ++i) fn(i); return; }
            std::vector<std::thread> th;
            const int chunk = (n + nth - 1) / nth;
            for (int t = 0; t < nth; ++t) {
                const int lo = t * chunk, hi = std::min(n, lo + chunk);
                if (lo >= hi) break;
                th.emplace_back([&, lo, hi]() { for (int i = lo; i < hi; ++i) fn(i); });
            }
            for (auto &x : th) x.join();
        };
        if (release) { py::gil_scoped_release rel; run(); } else { run(); }
    }

    void encode1(const Env &e, Out &o) {
        const GameContext &gc = e.gc;
        std::uint64_t &ov = *o.ovf;
        // ---------------- global token ----------------
        int g = o.tok(TT_GLOBAL, clampv(ENC_OFF, static_cast<int>(gc.boss), 64, ov),
                      clampv(SCREEN_OFF, static_cast<int>(gc.screenState), 16, ov));
        {
            float *f = o.f(g);
            const int hp = e.inCombat ? e.bc.player.curHp : gc.curHp;
            f[0] = hp / static_cast<float>(std::max(1, gc.maxHp)); f[1] = hp / 100.f; f[2] = gc.maxHp / 100.f;
            f[3] = gc.gold / 500.f; f[4] = gc.floorNum / 55.f; f[5 + std::min(3, std::max(0, gc.act - 1))] = 1.f;
            f[9] = (gc.curMapNodeY + 1) / 16.f; f[10] = e.inCombat;
            f[11] = gc.blueKey; f[12] = gc.greenKey; f[13] = gc.redKey; f[14] = gc.deck.size() / 40.f;
            f[15] = (e.inCombat ? e.bc.potionCapacity : gc.potionCapacity) / 5.f;
            f[16] = static_cast<int>(gc.curRoom) / 10.f;
            if (e.inCombat) {
                const Player &p = e.bc.player;
                f[17] = p.energy / 5.f; f[18] = p.block / 50.f; f[19] = e.bc.turn / 20.f; f[20] = p.strength / 10.f;
                f[21] = p.dexterity / 10.f; f[22] = p.artifact / 5.f; f[23] = p.cardsPlayedThisTurn / 10.f;
                f[24] = e.bc.cards.cardsInHand / 10.f; f[25] = e.bc.cards.drawPile.size() / 40.f;
                f[26] = e.bc.cards.discardPile.size() / 40.f; f[27] = e.bc.cards.exhaustPile.size() / 40.f;
                f[28] = p.energyPerTurn / 5.f; f[29] = static_cast<int>(p.stance) / 4.f;
                f[30] = e.bc.inputState == InputState::CARD_SELECT;
            }
        }
        // ---------------- relics, potions ----------------
        for (const auto &r : gc.relics.relics) {
            int k = o.tok(TT_RELIC, clampv(RELIC_OFF, static_cast<int>(r.id), 192, ov), SPECIAL_OFF + SP_NONE);
            if (k >= 0) o.f(k)[0] = r.data / 10.f;
        }
        int potTok[5] = {-1, -1, -1, -1, -1};
        {
            const int cap = e.inCombat ? e.bc.potionCapacity : gc.potionCapacity;
            for (int s = 0; s < cap && s < 5; ++s) {
                const Potion p = e.inCombat ? e.bc.potions[s] : gc.potions[s];
                if (p == Potion::EMPTY_POTION_SLOT || p == Potion::INVALID) continue;
                potTok[s] = o.tok(TT_POTION, clampv(POT_OFF, static_cast<int>(p), 48, ov), SPECIAL_OFF + SP_NONE);
                if (potTok[s] >= 0) { o.f(potTok[s])[0] = s / 5.f; o.f(potTok[s])[1] = potionRequiresTarget(p); }
            }
        }
        if (e.inCombat) encodeCombat(e, o, potTok); else encodeOut(e, o);
    }

    void encodeCombat(const Env &e, Out &o, const int potTok[5]) {
        const BattleContext &bc = e.bc;
        std::uint64_t &ov = *o.ovf;
        // player statuses (map-backed ones; flag-only statuses are not in the map)
        for (const auto &kv : bc.player.statusMap) {
            int k = o.tok(TT_PSTATUS, clampv(STATUS_OFF, static_cast<int>(kv.first), 96, ov), SPECIAL_OFF + SP_NONE);
            if (k >= 0) o.f(k)[0] = kv.second / 10.f;
        }
        // monsters
        int monTok[5] = {-1, -1, -1, -1, -1};
        for (int m = 0; m < bc.monsters.monsterCount && m < 5; ++m) {
            const Monster &mo = bc.monsters.arr[m];
            if (!mo.isAlive() && !mo.halfDead) continue;
            int k = o.tok(TT_MONSTER, clampv(MON_OFF, static_cast<int>(mo.id), 72, ov),
                          clampv(MOVE_OFF, static_cast<int>(mo.moveHistory[0]), 200, ov));
            monTok[m] = k;
            if (k < 0) continue;
            float *f = o.f(k);
            f[0] = mo.curHp / 100.f; f[1] = mo.maxHp / 100.f; f[2] = mo.curHp / static_cast<float>(std::max(1, mo.maxHp));
            f[3] = mo.block / 50.f;
            if (mo.isAttacking()) {
                DamageInfo d = mo.getMoveBaseDamage(bc);
                const int per = mo.calculateDamageToPlayer(bc, d.damage);
                f[4] = per / 30.f; f[5] = d.attackCount / 5.f; f[6] = per * d.attackCount / 60.f; f[7] = 1.f;
            }
            f[8] = mo.strength / 10.f; f[9] = mo.vulnerable / 5.f; f[10] = mo.weak / 5.f; f[11] = mo.artifact / 5.f;
            f[12] = mo.metallicize / 10.f; f[13] = mo.platedArmor / 10.f; f[14] = mo.poison / 20.f; f[15] = mo.regen / 10.f;
            f[16] = mo.halfDead; f[17] = mo.isTargetable(); f[18] = m / 5.f; f[19] = mo.blockReturn / 5.f;
            f[20] = mo.mark / 10.f; f[21] = mo.shackled / 5.f; f[22] = mo.lockOn / 5.f; f[23] = mo.choked / 5.f;
        }
        // cards: hand (in order), draw (sorted multiset), discard, exhaust
        const auto &cm = bc.cards;
        int handTok[10]; std::fill(handTok, handTok + 10, -1);
        for (int h = 0; h < cm.cardsInHand && h < 10; ++h) {
            const CardInstance &c = cm.hand[h];
            handTok[h] = o.tok(TT_HAND, clampv(CARD_OFF, static_cast<int>(c.id), 384, ov), SPECIAL_OFF + SP_COMBAT);
            if (handTok[h] >= 0) { cardFeats(o.f(handTok[h]), c); o.f(handTok[h])[15] = h / 10.f; }
        }
        // draw pile: sorted by (id, upgraded, cost) so token order carries no pile-order information
        std::vector<int> drawOrder(cm.drawPile.size());
        for (int i = 0; i < static_cast<int>(drawOrder.size()); ++i) drawOrder[i] = i;
        std::sort(drawOrder.begin(), drawOrder.end(), [&](int a, int b) {
            const auto &x = cm.drawPile[a]; const auto &y = cm.drawPile[b];
            if (x.id != y.id) return static_cast<int>(x.id) < static_cast<int>(y.id);
            if (x.upgraded != y.upgraded) return x.upgraded < y.upgraded;
            if (x.costForTurn != y.costForTurn) return x.costForTurn < y.costForTurn;
            return a < b;   // ties: identical-looking cards; pointer to either is equivalent for the player
        });
        std::vector<int> drawTok(cm.drawPile.size(), -1);
        for (int j : drawOrder) {
            const CardInstance &c = cm.drawPile[j];
            drawTok[j] = o.tok(TT_DRAW, clampv(CARD_OFF, static_cast<int>(c.id), 384, ov), SPECIAL_OFF + SP_COMBAT);
            if (drawTok[j] >= 0) cardFeats(o.f(drawTok[j]), c);
        }
        std::vector<int> discTok(cm.discardPile.size(), -1), exhTok(cm.exhaustPile.size(), -1);
        for (int j = 0; j < static_cast<int>(cm.discardPile.size()); ++j) {
            const CardInstance &c = cm.discardPile[j];
            discTok[j] = o.tok(TT_DISCARD, clampv(CARD_OFF, static_cast<int>(c.id), 384, ov), SPECIAL_OFF + SP_COMBAT);
            if (discTok[j] >= 0) cardFeats(o.f(discTok[j]), c);
        }
        for (int j = 0; j < static_cast<int>(cm.exhaustPile.size()); ++j) {
            const CardInstance &c = cm.exhaustPile[j];
            exhTok[j] = o.tok(TT_EXHAUST, clampv(CARD_OFF, static_cast<int>(c.id), 384, ov), SPECIAL_OFF + SP_COMBAT);
            if (exhTok[j] >= 0) cardFeats(o.f(exhTok[j]), c);
        }
        // card-select options that are not in a pile (codex / discovery)
        int selTok[3] = {-1, -1, -1};
        const bool cardSelect = bc.inputState == InputState::CARD_SELECT;
        const CardSelectTask task = bc.cardSelectInfo.cardSelectTask;
        if (cardSelect && (task == CardSelectTask::CODEX || task == CardSelectTask::DISCOVERY)) {
            for (int k = 0; k < 3; ++k) {
                selTok[k] = o.tok(TT_SELECT_CARD, clampv(CARD_OFF, static_cast<int>(bc.cardSelectInfo.cards[k]), 384, ov),
                                  clampv(TASK_OFF, static_cast<int>(task), 24, ov));
            }
        }
        // actions, in the exact enumeration order
        auto acts = search::Action::getAllActionsInState(bc);
        for (const auto &a : acts) {
            const auto ty = a.getActionType();
            int k = -1;
            if (ty == search::ActionType::CARD) {
                const int s = a.getSourceIdx(), t = a.getTargetIdx();
                const int p0 = s >= 0 && s < 10 ? handTok[s] : -1;
                const bool tgt = s >= 0 && s < cm.cardsInHand && cm.hand[s].requiresTarget();
                k = o.act(AT_PLAY, SPECIAL_OFF + SP_NONE, p0, tgt && t >= 0 && t < 5 ? monTok[t] : -1);
            } else if (ty == search::ActionType::POTION) {
                const int s = a.getSourceIdx(), t = a.getTargetIdx();
                const int p0 = s >= 0 && s < 5 ? potTok[s] : -1;
                if (t > 5) k = o.act(AT_POTION_DISCARD, SPECIAL_OFF + SP_NONE, p0, -1);
                else {
                    const bool tgt = s >= 0 && s < 5 && potionRequiresTarget(bc.potions[s]);
                    k = o.act(AT_POTION, SPECIAL_OFF + SP_NONE, p0, tgt && t >= 0 && t < 5 ? monTok[t] : -1);
                }
            } else if (ty == search::ActionType::SINGLE_CARD_SELECT) {
                const int s = a.getSelectIdx();
                int p0 = -1;
                switch (task) {
                    case CardSelectTask::CODEX: case CardSelectTask::DISCOVERY:
                        p0 = s >= 0 && s < 3 ? selTok[s] : -1; break;
                    case CardSelectTask::HEADBUTT: case CardSelectTask::LIQUID_MEMORIES_POTION:
                        p0 = s >= 0 && s < static_cast<int>(discTok.size()) ? discTok[s] : -1; break;
                    case CardSelectTask::EXHUME:
                        p0 = s >= 0 && s < static_cast<int>(exhTok.size()) ? exhTok[s] : -1; break;
                    case CardSelectTask::SECRET_TECHNIQUE: case CardSelectTask::SECRET_WEAPON:
                        p0 = s >= 0 && s < static_cast<int>(drawTok.size()) ? drawTok[s] : -1; break;
                    default:
                        p0 = s >= 0 && s < 10 ? handTok[s] : -1; break;
                }
                k = o.act(AT_SELECT, clampv(TASK_OFF, static_cast<int>(task), 24, ov), p0, -1);
            } else if (ty == search::ActionType::MULTI_CARD_SELECT) {
                k = o.act(AT_MULTI_NONE, clampv(TASK_OFF, static_cast<int>(task), 24, ov), -1, -1);
            } else {
                k = o.act(AT_END_TURN, SPECIAL_OFF + SP_NONE, -1, -1);
            }
            (void)k;
        }
    }

    void encodeOut(const Env &e, Out &o) {
        const GameContext &gc = e.gc;
        std::uint64_t &ov = *o.ovf;
        for (int i = 0; i < static_cast<int>(gc.deck.size()); ++i) {
            const Card &c = gc.deck.cards[i];
            int k = o.tok(TT_DECK, clampv(CARD_OFF, static_cast<int>(c.id), 384, ov), SPECIAL_OFF + SP_OUT);
            if (k >= 0) deckCardFeats(o.f(k), c);
        }
        auto acts = search::GameAction::getAllActionsInState(gc);
        const ScreenState ss = gc.screenState;
        if (ss == ScreenState::REWARDS) {
            const Rewards &r = gc.info.rewardsContainer;
            int goldTok[2] = {-1, -1}, relTok[3] = {-1, -1, -1}, potT[5] = {-1, -1, -1, -1, -1}, keyTok = -1;
            int cardTok[5][4]; for (auto &row : cardTok) std::fill(row, row + 4, -1);
            for (int i = 0; i < r.goldRewardCount && i < 2; ++i) {
                goldTok[i] = o.tok(TT_OPT_OTHER, SPECIAL_OFF + SP_GOLD, SPECIAL_OFF + SP_REWARD);
                if (goldTok[i] >= 0) o.f(goldTok[i])[0] = r.gold[i] / 100.f;
            }
            for (int i = 0; i < r.cardRewardCount && i < 5; ++i) {
                for (int x = 0; x < static_cast<int>(r.cardRewards[i].size()) && x < 4; ++x) {
                    const Card &c = r.cardRewards[i][x];
                    cardTok[i][x] = o.tok(TT_OPT_CARD, clampv(CARD_OFF, static_cast<int>(c.id), 384, ov), SPECIAL_OFF + SP_REWARD);
                    if (cardTok[i][x] >= 0) { deckCardFeats(o.f(cardTok[i][x]), c); o.f(cardTok[i][x])[1] = i / 5.f; }
                }
            }
            for (int i = 0; i < r.relicCount && i < 3; ++i)
                relTok[i] = o.tok(TT_OPT_RELIC, clampv(RELIC_OFF, static_cast<int>(r.relics[i]), 192, ov), SPECIAL_OFF + SP_REWARD);
            for (int i = 0; i < r.potionCount && i < 5; ++i)
                potT[i] = o.tok(TT_OPT_POTION, clampv(POT_OFF, static_cast<int>(r.potions[i]), 48, ov), SPECIAL_OFF + SP_REWARD);
            if (r.emeraldKey || r.sapphireKey) {
                keyTok = o.tok(TT_OPT_OTHER, SPECIAL_OFF + SP_KEY, SPECIAL_OFF + SP_REWARD);
                if (keyTok >= 0) { o.f(keyTok)[0] = r.emeraldKey; o.f(keyTok)[1] = r.sapphireKey; }
            }
            using RT = search::GameAction::RewardsActionType;
            for (const auto &a : acts) {
                const int i1 = a.getIdx1(), i2 = a.getIdx2();
                switch (a.getRewardsActionType()) {
                    case RT::GOLD: o.act(AT_REWARD_GOLD, SPECIAL_OFF + SP_NONE, i1 < 2 ? goldTok[i1] : -1, -1); break;
                    case RT::CARD: o.act(AT_REWARD_CARD, SPECIAL_OFF + SP_NONE, i1 < 5 && i2 < 4 ? cardTok[i1][i2] : -1, -1); break;
                    case RT::RELIC: o.act(AT_REWARD_RELIC, SPECIAL_OFF + SP_NONE, i1 < 3 ? relTok[i1] : -1, -1); break;
                    case RT::POTION: o.act(AT_REWARD_POTION, SPECIAL_OFF + SP_NONE, i1 < 5 ? potT[i1] : -1, -1); break;
                    case RT::KEY: o.act(AT_REWARD_KEY, SPECIAL_OFF + SP_NONE, keyTok, -1); break;
                    case RT::SKIP: o.act(AT_SKIP, SPECIAL_OFF + SP_REWARD, -1, -1); break;
                    default: o.act(AT_OTHER, SPECIAL_OFF + SP_REWARD, -1, -1); break;
                }
            }
        } else if (ss == ScreenState::BOSS_RELIC_REWARDS) {
            int rt[3];
            for (int i = 0; i < 3; ++i)
                rt[i] = o.tok(TT_OPT_RELIC, clampv(RELIC_OFF, static_cast<int>(gc.info.bossRelics[i]), 192, ov), SPECIAL_OFF + SP_REWARD);
            for (const auto &a : acts) {
                const int i1 = a.getIdx1();
                if (i1 < 3) o.act(AT_BOSS_RELIC, SPECIAL_OFF + SP_NONE, rt[i1], -1);
                else o.act(AT_SKIP, SPECIAL_OFF + SP_NONE, -1, -1);
            }
        } else if (ss == ScreenState::CARD_SELECT) {
            const int sel = clampv(SELECT_OFF, static_cast<int>(gc.info.selectScreenType), 16, ov);
            std::vector<int> st(gc.info.toSelectCards.size(), -1);
            for (int i = 0; i < static_cast<int>(st.size()); ++i) {
                const Card &c = gc.info.toSelectCards[i].card;
                st[i] = o.tok(TT_OPT_CARD, clampv(CARD_OFF, static_cast<int>(c.id), 384, ov), sel);
                if (st[i] >= 0) { deckCardFeats(o.f(st[i]), c); o.f(st[i])[2] = gc.info.toSelectCount / 3.f; }
            }
            for (const auto &a : acts) {
                const int i1 = a.getIdx1();
                o.act(AT_CARD_SELECT, sel, i1 < static_cast<int>(st.size()) ? st[i1] : -1, -1);
            }
        } else if (ss == ScreenState::MAP_SCREEN) {
            std::array<std::array<PathStat, 7>, 15> memo{};
            std::array<std::array<bool, 7>, 15> have{};
            const int y1 = gc.curMapNodeY + 1;
            for (const auto &a : acts) {
                const int x = a.getIdx1();
                int k = -1;
                if (gc.map && gc.curMapNodeY < 14 && x >= 0 && x < 7) {
                    const MapNode &nd = gc.map->getNode(x, y1);
                    k = o.tok(TT_OPT_MAP, clampv(ROOM_OFF, static_cast<int>(nd.room), 16, ov), SPECIAL_OFF + SP_NONE);
                    if (k >= 0) {
                        PathStat s = pathStat(*gc.map, x, y1, memo, have);
                        float *f = o.f(k);
                        f[0] = x / 7.f; f[1] = y1 / 15.f;
                        for (int i = 0; i < 6; ++i) { f[2 + i] = s.mx[i] / 8.f; f[8 + i] = s.mn[i] / 8.f; }
                        f[14] = gc.map->burningEliteX == x && gc.map->burningEliteY == y1;
                    }
                } else {
                    k = o.tok(TT_OPT_MAP, ROOM_OFF + static_cast<int>(Room::BOSS), SPECIAL_OFF + SP_NONE);
                }
                o.act(AT_MAP, SPECIAL_OFF + SP_NONE, k, -1);
            }
        } else if (ss == ScreenState::EVENT_SCREEN) {
            const int ev = clampv(EVENT_OFF, static_cast<int>(gc.curEvent), 64, ov);
            for (const auto &a : acts) {
                const int i1 = a.getIdx1();
                int k;
                if (gc.curEvent == Event::NEOW && i1 >= 0 && i1 < 4) {
                    const auto &op = gc.info.neowRewards[i1];
                    k = o.tok(TT_OPT_EVENT, clampv(NEOWB_OFF, static_cast<int>(op.r), 32, ov), clampv(NEOWD_OFF, static_cast<int>(op.d), 16, ov));
                } else {
                    k = o.tok(TT_OPT_EVENT, ev, clampv(OPT_OFF, i1, 16, ov));
                    if (k >= 0) {
                        float *f = o.f(k);
                        f[0] = gc.info.hpAmount0 / 50.f; f[1] = gc.info.hpAmount1 / 50.f; f[2] = gc.info.hpAmount2 / 50.f;
                        f[3] = gc.info.gold / 200.f; f[4] = gc.info.eventData / 10.f;
                    }
                }
                o.act(AT_EVENT, clampv(OPT_OFF, i1, 16, ov), k, -1);
            }
        } else if (ss == ScreenState::SHOP_ROOM) {
            const Shop &s = gc.info.shop;
            int ct[7], rt[3], pt[3];
            for (int i = 0; i < 7; ++i) {
                ct[i] = -1;
                if (s.prices[i] == -1) continue;
                ct[i] = o.tok(TT_OPT_CARD, clampv(CARD_OFF, static_cast<int>(s.cards[i].id), 384, ov), SPECIAL_OFF + SP_SHOP);
                if (ct[i] >= 0) { deckCardFeats(o.f(ct[i]), s.cards[i]); o.f(ct[i])[1] = s.prices[i] / 300.f; o.f(ct[i])[2] = gc.gold >= s.prices[i]; o.f(ct[i])[3] = i >= 5; }
            }
            for (int i = 0; i < 3; ++i) {
                rt[i] = -1; pt[i] = -1;
                if (s.prices[7 + i] != -1) {
                    rt[i] = o.tok(TT_OPT_RELIC, clampv(RELIC_OFF, static_cast<int>(s.relics[i]), 192, ov), SPECIAL_OFF + SP_SHOP);
                    if (rt[i] >= 0) { o.f(rt[i])[1] = s.prices[7 + i] / 300.f; o.f(rt[i])[2] = gc.gold >= s.prices[7 + i]; }
                }
                if (s.prices[10 + i] != -1) {
                    pt[i] = o.tok(TT_OPT_POTION, clampv(POT_OFF, static_cast<int>(s.potions[i]), 48, ov), SPECIAL_OFF + SP_SHOP);
                    if (pt[i] >= 0) { o.f(pt[i])[1] = s.prices[10 + i] / 300.f; o.f(pt[i])[2] = gc.gold >= s.prices[10 + i]; }
                }
            }
            using RT = search::GameAction::RewardsActionType;
            for (const auto &a : acts) {
                const int i1 = a.getIdx1();
                int k = -1;
                switch (a.getRewardsActionType()) {
                    case RT::CARD: k = o.act(AT_SHOP_CARD, SPECIAL_OFF + SP_SHOP, i1 < 7 ? ct[i1] : -1, -1); break;
                    case RT::RELIC: k = o.act(AT_SHOP_RELIC, SPECIAL_OFF + SP_SHOP, i1 < 3 ? rt[i1] : -1, -1); break;
                    case RT::POTION: k = o.act(AT_SHOP_POTION, SPECIAL_OFF + SP_SHOP, i1 < 3 ? pt[i1] : -1, -1); break;
                    case RT::CARD_REMOVE: k = o.act(AT_SHOP_REMOVE, SPECIAL_OFF + SP_SHOP, -1, -1);
                        if (k >= 0) o.af[k * AF] = s.removeCost / 200.f; break;
                    case RT::SKIP: k = o.act(AT_SKIP, SPECIAL_OFF + SP_SHOP, -1, -1); break;
                    default: k = o.act(AT_OTHER, SPECIAL_OFF + SP_SHOP, -1, -1); break;
                }
            }
        } else if (ss == ScreenState::REST_ROOM) {
            for (const auto &a : acts) o.act(AT_REST, clampv(OPT_OFF, a.getIdx1(), 16, ov), -1, -1);
        } else if (ss == ScreenState::TREASURE_ROOM) {
            for (const auto &a : acts) o.act(AT_TREASURE, clampv(OPT_OFF, a.getIdx1(), 16, ov), -1, -1);
        } else {
            for (const auto &a : acts) o.act(AT_OTHER, clampv(OPT_OFF, a.getIdx1(), 16, ov), -1, -1);
        }
    }
};

}  // namespace vec

PYBIND11_MODULE(sts_vecenv, m) {
    m.doc() = "vectorized sts_lightspeed environment with honest entity-token encoding (P0)";
    py::class_<vec::VecEnv>(m, "VecEnv", py::module_local())
        .def(py::init<int, int, int>(), py::arg("n"), py::arg("ascension") = 0, py::arg("nthreads") = 1)
        .def("size", &vec::VecEnv::size)
        .def("reset", &vec::VecEnv::reset)
        .def("save", &vec::VecEnv::save)
        .def("restore", &vec::VecEnv::restore, py::arg("i"), py::arg("slot"), py::arg("det") = 0)
        .def("info", &vec::VecEnv::info)
        .def("clear_snaps", &vec::VecEnv::clear_snaps)
        .def("copy_to", &vec::VecEnv::copy_to, py::arg("dst"), py::arg("i"), py::arg("j"), py::arg("det") = 0)
        .def("n_snaps", &vec::VecEnv::n_snaps)
        .def("step", &vec::VecEnv::step)
        .def("step1", &vec::VecEnv::step1)
        .def("state", &vec::VecEnv::state)
        .def("encode", &vec::VecEnv::encode)
        .def_readonly("overflow", &vec::VecEnv::overflow);
    m.def("consts", &vec::VecEnv::consts);
}
