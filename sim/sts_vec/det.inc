// ---------------------------------------------------------------------------
namespace sts { namespace honest {

static inline std::uint64_t splitmix64(std::uint64_t &x) {
    std::uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline void reseed(Random &r, std::uint64_t &st, bool keepCounter=true) {
    const int c = r.counter;
    r = Random(splitmix64(st));
    if (keepCounter) { r.setCounter(c); }
}

static GameContext copyGame(const GameContext &gc) {
    GameContext c(gc);
    if (gc.map) { c.map = std::make_shared<Map>(*gc.map); }
    return c;
}

static void determinizeGame(GameContext &gc, std::uint64_t s) {
    std::uint64_t st = s ^ 0xA5A5A5A55A5A5A5AULL;
    // Per-floor / per-battle RNGs and future-act maps+bosses are all derived
    // from gc.seed, so the hidden seed itself is replaced.
    gc.seed = splitmix64(st);
    reseed(gc.aiRng, st);        reseed(gc.cardRandomRng, st);
    reseed(gc.cardRng, st);      reseed(gc.eventRng, st);
    reseed(gc.mathUtilRng, st);  reseed(gc.merchantRng, st);
    reseed(gc.miscRng, st);      reseed(gc.monsterHpRng, st);
    reseed(gc.monsterRng, st);   reseed(gc.neowRng, st);
    reseed(gc.potionRng, st);    reseed(gc.relicRng, st);
    reseed(gc.shuffleRng, st);   reseed(gc.treasureRng, st);

    // Pre-generated hidden queues: keep the already-consumed prefix, resample
    // the unseen remainder with the same generators/constraints the game uses.
    if (gc.act >= 1 && gc.act <= 3) {
        const int a = gc.act - 1;
        const int weakN = gc.act == 1 ? 3 : 2;
        const int off = std::min<int>(gc.monsterListOffset, gc.monsterList.size());
        const int oldSize = gc.monsterList.size();
        if (off < oldSize) {
            fixed_list<MonsterEncounter, 16> prefix;
            for (int i = 0; i < off; ++i) { prefix.push_back(gc.monsterList[i]); }
            gc.monsterList = prefix;
            const bool fullGen = oldSize == weakN + 13;
            if (fullGen) {
                const int remWeak = weakN - off;
                if (remWeak > 0) {
                    gc.populateMonsterList(MonsterEncounterPool::weakEnemies[a], MonsterEncounterPool::weakWeights[a],
                                           MonsterEncounterPool::weakCount[a], remWeak);
                }
                if (off <= weakN && !gc.monsterList.empty()) {
                    gc.populateFirstStrongEnemy(MonsterEncounterPool::strongEnemies[a], MonsterEncounterPool::strongWeights[a],
                                                MonsterEncounterPool::strongCount[a]);
                }
            }
            const int remStrong = oldSize - static_cast<int>(gc.monsterList.size());
            if (remStrong > 0) {
                gc.populateMonsterList(MonsterEncounterPool::strongEnemies[a], MonsterEncounterPool::strongWeights[a],
                                       MonsterEncounterPool::strongCount[a], remStrong);
            }
        }
        const int eoff = std::min<int>(gc.eliteMonsterListOffset, gc.eliteMonsterList.size());
        const int eSize = gc.eliteMonsterList.size();
        if (eoff < eSize) {
            fixed_list<MonsterEncounter, 10> eprefix;
            for (int i = 0; i < eoff; ++i) { eprefix.push_back(gc.eliteMonsterList[i]); }
            gc.eliteMonsterList = eprefix;
            while (static_cast<int>(gc.eliteMonsterList.size()) < eSize) {
                float roll = gc.monsterRng.random();
                int idx = roll < 1.0f/3 ? 0 : (roll < 2.0f/3 ? 1 : 2);
                auto toAdd = MonsterEncounterPool::elites[a][idx];
                if (gc.eliteMonsterList.empty() || toAdd != gc.eliteMonsterList.back()) {
                    gc.eliteMonsterList.push_back(toAdd);
                }
            }
        }
    }
    // Relic pools are consumed in order (front for rewards, back for shops):
    // their order is hidden, so reshuffle the remaining pools.
    java::Collections::shuffle(gc.commonRelicPool.begin(), gc.commonRelicPool.end(), java::Random(gc.relicRng.nextLong()));
    java::Collections::shuffle(gc.uncommonRelicPool.begin(), gc.uncommonRelicPool.end(), java::Random(gc.relicRng.nextLong()));
    java::Collections::shuffle(gc.rareRelicPool.begin(), gc.rareRelicPool.end(), java::Random(gc.relicRng.nextLong()));
    java::Collections::shuffle(gc.shopRelicPool.begin(), gc.shopRelicPool.end(), java::Random(gc.relicRng.nextLong()));
    java::Collections::shuffle(gc.bossRelicPool.begin(), gc.bossRelicPool.end(), java::Random(gc.relicRng.nextLong()));
    // Event/shrine lists are sampled through eventRng (reseeded above); their
    // membership is public game knowledge, so they are left as-is.
}

static void determinizeBattle(BattleContext &bc, std::uint64_t s) {
    std::uint64_t st = s ^ 0x3C3C3C3CC3C3C3C3ULL;
    bc.seed = splitmix64(st);
    reseed(bc.aiRng, st);        reseed(bc.cardRandomRng, st);
    reseed(bc.miscRng, st);      reseed(bc.monsterHpRng, st);
    reseed(bc.potionRng, st);    reseed(bc.shuffleRng, st);
    // Draw-pile order is hidden: Fisher-Yates over the current draw pile.
    auto &dp = bc.cards.drawPile;
    const int n = dp.size();
    for (int i = n - 1; i > 0; --i) {
        int j = static_cast<int>(splitmix64(st) % static_cast<std::uint64_t>(i + 1));
        std::swap(dp[i], dp[j]);
    }
}

}} // namespace sts::honest

// honest_rollout
// ---------------------------------------------------------------------------
