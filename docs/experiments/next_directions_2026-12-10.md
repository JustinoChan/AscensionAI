# Next directions (2026-12-10, draft for review)

**Confirmed mainline:** rl15 + boss γ0.99, **47.1%** on 1000 fresh seeds (weekly check, 2026-12-07).

**Bottleneck:** still boss combat, with deck quality as the upstream cause.
- Bosses cause 60% of losses, and the five Act 2/3 killers are won only 77–82% of the time once reached.
- Losers enter bosses with about the same HP as winners. The deck, not the path, decides those fights.
- Pathing and events are minor: event deaths are under 1%.

## Settled: no gain, do not repeat

| area | what failed |
|---|---|
| combat net | exi2–exi6 retrains (wide, afterstate, fresh init) all tie exi1 |
| deeper search | MCTS (all variants); K=128 and 2-ply at bosses |
| horizon | γ in all fights (helps only at bosses) |
| boss policy | boss RL prior (#2) |
| deck PPO | rounds 16–17 (saturated); act-level paired deck RL (#3) — round 2 was **significantly worse** (227 vs 257) |
| potions | PV15 / PV20, boss-PV rules |

**Diagnosis of #3:** the per-act reward ("beat this act's boss") taught the policy to win the current act at the expense of later ones.

## Ranked ideas (expected gain per laptop-day)

### 1. Paired whole-run returns for the deck policy (fixes #3's reward)

**Idea:** keep #3's pairing (greedy prefix, sampled acts), but let every member **continue greedily to the end of the run**. The reward is the run outcome (win + floor/50). Credit still goes only to the sampled act's decisions.

**Why it might work:**
- Pairing removes most of the variance that made whole-run PPO saturate.
- The reward can no longer trade later acts for the current one.

**Cost:** about 2× #3 per iteration (members play to the end); about 2 days including 2 rounds. Expected +1–3 points.

**Gate:** eval500 vs 257, then the weekly check.

### 2. Run-value critic as a deck planner

**Idea:** train V(run state) on the ~150k+ logged mainline and eval games already on disk (state → eventual win). At out-of-combat decisions, score the top-k candidates by V(afterstate) and blend that score with the policy (honest: public state only).

**Why it might work:** a planner-side change that the policy-gradient rounds never used. It is learned from far more games than any single PPO round sees.

**Cost:** about 1.5 days. Expected +1–3 points. Risk: value noise, as with the combat V.

**Gate:** offline AUC on held-out runs, then eval500.

### 3. Per-boss search settings (cheap tuning)

**Idea:** per-encounter c / γ / K at the five killer bosses (for example, higher γ against Time Eater and Awakened One), chosen on a screen and then confirmed.

**Why it might work:** the global settings are compromises; boss gates showed per-boss differences (Collector vs Donu & Deca moved in opposite directions under MCTS and 2-ply).

**Cost:** about 1 day. Expected +0.5–2 points, compute-neutral.

**Gate:** continuation gate from the Act 2 boss (280 seeds), then eval500.

### 4. Noise-aware 1-ply

**Status:** replication pending.
- First gate: +8/271 runs, p=0.38, about 5% faster.
- If the replication passes (p<0.25), eval500. If not, park it.

**Cost:** already built.

**Gate:** continuation gate, then eval500.

### 5. Elite and route policy, targeted

**Idea:** add an auxiliary RL objective on path choices only (elite count, rest vs smith before the boss), with paired act returns (as in idea 1).

**Why it might work:** route decisions are few and high-leverage, and paired returns make them learnable.

**Cost:** about 2 days. Expected +0.5–2 points.

**Gate:** eval500.

### 6. Human-imitation warm start (last resort)

**Idea:** BC the deck and route policy on winning Ironclad A0 runs from the public 77M-run dump, then fine-tune with idea 1. This is the largest likely gain for deck building.

**Cost:** about 3 days (download, parse, ID mapping, BC, PPO). It needs JustinoChan's OK; parked per his preference for real RL.

**Gate:** eval500.

## Power (paired McNemar, ~25–30% discordant runs)

| test | runs | minimum net win difference detectable at 80% power |
|---|---|---|
| continuation gate, 280 seeds (p<0.25) | ~270 | **~6 points**; a true +3 is caught only ~35–40% of the time |
| eval500 (p<0.05) | 500 | **~7 points**; a +3 effect usually looks "n.s." |
| weekly 1000 fresh seeds (p<0.05) | 1000 | **~5 points** |

**Implication:** single small gains (+1–3) are only visible by stacking them and confirming weekly. Prefer ideas with a plausible effect of +3 or more, and treat any gate p<0.25 as a screen, not as proof.
