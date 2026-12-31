# RL gap facts and self-play throughput (2026-12-10)

> **Note, 2026-12-28:** every win rate of ours on this page is a simulator result, not a real-game win rate. The simulator has [known differences from the real game](https://justinochan.github.io/AscensionAI/#known-differences).

These are the facts the scale-up plan ([rl_scaleup_plan_2026-12-10.md](rl_scaleup_plan_2026-12-10.md)) builds on. Part A comes from code and logs. Part B is a new benchmark on 100 fresh seeds.

## Part A: facts from code and logs

### 1. Combat net exi1 (`nets/exi1/rollout.npz`)

- **Architecture:** MLP. The policy trunk is 1235 → 512 → 256 → 256 (GELU), then a 128-way action head. A separate value trunk is 1235 → 256 → 256 → 1.
- **Parameters:** 1.25M.
- **Input (1235 features):**
  - obs1200: the sts_lightspeed NN observation (HP, gold, deck, relics, potions, map, combat state) divided by its maxima.
  - 35 hand-made combat features (`combat_features.combat_block`).
- **Policy head:** trained by expert iteration (ExIt). The target is a soft distribution over honest K=64 1-ply search scores, with τ=1.
- **Value head:**
  - Exists, but the mainline does not use it.
  - Used only by the failed MCTS variants. Target: realized discounted fight return.
- **Mainline uses:**
  - root prior: Q + 5 · log π;
  - play-out policy inside the C++ rollouts.

### 2. Deck / out-of-combat policy rl15 (`nets/rl15/pol_gate.npz`)

- **Architecture:** a candidate scorer, 2444 → 256 → 256 → 1 (GELU), softmax over the legal options.
- **Parameters:** 0.69M.
- **Input per candidate (2444):**
  - obs1200 now;
  - obs1200 after taking that option on a determinized copy, minus obs1200 now;
  - 16-dim screen one-hot;
  - 2 × 14 map-summary features, now and after.
- **Training:** PPO, warm-started from behaviour cloning. Reward: run win + floor/50 (+0.3 per boss in some rounds).

### 3. Total training experience to date

| what | count |
|---|---|
| full runs played for deck-policy PPO (29 rounds incl. validation games) | **≈280,000** |
| search-labelled combat states (all ExIt / AZ collections) | **≈1.36M** |

At ~330 decisions per run (Part B), that is roughly 90M decisions. Most were not on-policy for the current stack.

### 4. What the combat search maximizes at a fight's end

The 1-ply score of a candidate is the mean over K sampled worlds of a discounted play-out return, plus two adjustments.

- **Play-out step reward:** ΔHP + 0.5 × enemy HP removed.
- **Terminal:** +50 if the fight is won, −50 if lost.
- **Discount:** γ = 0.97 (0.99 in boss fights).
- **Cap:** 200 steps.
- **Root adjustments:**
  - **+ 5 · log π_exi1(a)**;
  - **− POTION_VALUE (10)** if the candidate drinks a potion.

**Nothing in it is tied to the probability of winning the run.** Gold, max HP, card rewards, relics and potions carried forward all have value 0. The only exception is the flat 10-HP potion price. The bridging step (below) is the first attempt to tie it to run-win probability.

### 5. Simulator

- **Engine:** sts_lightspeed (C++, pybind11), with our honest-search bindings (`rollout_qb`, `CombatNet`, `mcts_root`).
- **Raw speed, one core** (`bench_simspeed.py`: 80 live combat states, K=64 × top-6 play-outs):

| play-out policy | combat steps/s | ms per K=64 1-ply decision |
|---|---|---|
| cheap built-in policy (no net) | **222,000** | 12 |
| exi1 net per step (CPU, batch 1) | **4,200** | 546 |

**98% of search time is batch-1 network inference on the CPU, not simulation.**

### 6. Wall time per mainline run (K=64)

- **eval500:** mean 487 s per run on one process (median 468), 16 processes in parallel. That is about **100 runs/hour on the whole laptop**.
- **Profile (K=4 benchmark below):** 93% of CPU is in C++ play-outs (dominated by net inference, see 5), 2% in deck-policy inference, about 5% Python overhead. K=64 has the same structure, with an even larger play-out share.

## Part B: self-play throughput benchmark (100 fresh seeds)

**Setup:**
- Seeds 1018000013 + i·434, i = 0..99, logged in SEED_SETS.md.
- rl15 deck policy for every arm.
- Combat played three ways:
  - **greedy** = argmax of the exi1 policy, no search;
  - **k4 / k8** = honest 1-ply with K sampled worlds, otherwise mainline settings (prior c=5, exi1 play-outs, PV10, boss γ 0.99).
- One single-threaded process per run at nice 19, while the job queue used the other cores. **CPU seconds are the clean measure;** wall time is inflated by contention.

| combat | wins | mean floor | CPU s / run | runs / core-day | decisions / s / core |
|---|---|---|---|---|---|
| exi1 greedy, no search | **3/100 (3%)** | 23.6 | **0.9** | ~96,000 | ~370 |
| 1-ply K=4 | **23/100 (23%)** | 37.9 | 25 | ~3,400 | ~20 |
| 1-ply K=8 | **29/100 (29%)** | 39.9 | 33 | ~2,600 | ~12 |
| mainline K=64 (eval500, for reference) | 51% (eval500) | 43.7 | ~490 | ~180 | ~1 |

- About 330 decisions per run in greedy play: ~236 combat and ~96 other.
- On the whole laptop (~14 usable cores):
  - greedy ≈ 1.3M runs/day;
  - K=4 ≈ 48k;
  - K=64 ≈ 2.5k.

### What this means for the rebuild

1. **The current combat net is not a standalone player.**
   - Greedy exi1 wins 3%, against 23% with only 4 sampled worlds and ~51% with 64.
   - It was trained as a *prior for search* (soft targets over 6 pruned candidates), not as a policy.
   - P1 must train a network that plays well **without** search. Self-play cannot simply run today's net faster.
2. **Search on every move caps us at ~50k games/day even at K=4.** Using search as a teacher on a fraction of moves (e.g. 10% at K=8) costs about 4 s per run on top of greedy play, so about 300k runs/day. Pure greedy self-play is about 1.3M/day.
3. **Inference, not simulation, is the bottleneck.** The simulator alone does 222k steps/s per core. Batching inference across many games (GPU, or large CPU batches) is where the P0 speed-up comes from.
4. **The deck network is cheap** (0.3–0.45 s per run), but its features need a determinized look-ahead per option. P1's entity encoder will replace this with direct features.

## Bridging step status: run-win value W

- **W1:**
  - `w_train.py`, MLP 1205 → 512 → 256 → 1, ≈0.75M params.
  - Trained on 350k REWARDS / MAP states from deck-PPO rounds 11–17 (~35k runs), 10% of runs held out.
  - **Held-out AUC 0.734**, log-loss 0.561 vs 0.655 for a constant, **ECE 0.016** (well calibrated).
  - Overfits after the first epoch.
  - **W2** (dropout + weight decay, `w_train2.py`): AUC 0.734, log-loss 0.560, ECE 0.012. It is marginally better, so the gate (job 188) will use it.
- **Flag `HONEST_W_NET` (default off, byte-identical when off):**
  - Replaces the flat POTION_VALUE with a W-based price: [W(s) − W(s with one potion slot emptied)] / (dW/dHP), in HP units.
  - Smoke test: W prices potions at **~1.5–3 HP**, against the hand-tuned flat 10.
  - That is suspicious. The potion-slot fields are probably confounded in logged data, so W may undervalue potions.
  - The gate will tell.
- **Queued as job 188:**
  - Continuation gate from Act 2 entry, 280 fresh seeds (1019000013 + w·31 + i·434), base PV10 vs W-priced.
  - Then eval500 vs 257 on PASS.
  - It runs after job 186 (paired-run deck RL).
- **Deviation from Apotheosis eq. 6:** we price only the potion term at the root, in HP units, rather than adding a W term at every play-out terminal. A per-terminal W needs W inside the C++ play-outs; that belongs in P1.
