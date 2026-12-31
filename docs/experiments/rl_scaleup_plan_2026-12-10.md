# Breaking the ~50% wall: how we compare with current RL practice, and a scale-up plan (2026-12-10)

> **Note, 2026-12-28:** every win rate of ours on this page is a simulator result, not a real-game win rate. The simulator has [known differences from the real game](https://justinochan.github.io/AscensionAI/#known-differences), and their effect hasn't been measured.

**Where we are:** the confirmed mainline wins **47.1%** of Ironclad A0 runs on fresh seeds. Since then, about 10 attempts (combat-net retrains, MCTS, boss RL, three styles of deck PPO, search tweaks) have each landed between −3 and +2 points.

## What the strongest recent Slay the Spire agents do

Both are on the sequel (StS2). Numbers are not directly comparable to ours, but the methods are.

| | AlphaDefect (arXiv 2611.31076) | Zero-search RL (arXiv 2611.12088) | **us** |
|---|---|---|---|
| result | 62–77% at **A10** (greedy policy), 68–80% with search | 80.2% at **A0**, no search at test time | 47% at A0 |
| algorithm | PPO, GAE | PPO, GAE λ=0.99, 65k samples per update | PPO for deck only; combat is search + imitation |
| one net for combat + deck? | **yes**: shared encoder, two heads | **yes** | **no**: three separate pieces (deck MLP, combat prior MLP, 1-ply search) |
| state encoding | **transformer over entities** (cards, enemies, relics) with ID embeddings; engine-computed card effects as inputs | transformer over up to 192 entity tokens; actions point at entities | flat 1235-number vector into an MLP |
| reward | shaped: per floor, elites, bosses, win | shaped: +floor, +elite, +boss, +win, −death, potential-based HP | win + floor/50 (+0.3 per boss) |
| **training scale** | **1.3–6.7 billion decisions** per character, 5–10k decisions/s, 25 days | **~1–1.7 billion decisions** | about **10–20k games per PPO round** (~1–2M decisions); ~100 games/hour |
| curriculum | **restarts from saved states**, extra practice on fights the agent tends to lose (boss practice weighted by difficulty) | **failure-driven restarts**: replay to saved act/combat states, sampled by recent losses (+50% vs uniform in their ablation) | none; every game starts at floor 1 |
| hidden info | policy honest; **critic sees draw order / RNG** (asymmetric actor-critic, training only) | honest (no RNG, unordered piles) | honest |

### Two StS1 agents that are honest about the seed

Both are Ironclad A20 + Heart, the hardest setting, as reported on their own pages. Neither reads the true seed.

- **Amber Eye** ([8e9f.github.io/amber_eye](https://8e9f.github.io/amber_eye/)):
  - **Gumbel AlphaZero** with one network for the whole game.
  - **13.8M self-play games in about a month on one 8-core desktop.**
  - Wins **90/100**.
- **Apotheosis** ([report 001](https://sts-apotheosis.github.io/report-001.html)):
  - **93.5%** with the greedy policy, **97.1%** with search.
  - The MIT repo has inference code only.
  - Its fight-end reward (eq. 6) is ΔHP plus, on a win, the change in a learned **run-win value**. The "after" state is compared with the same state with potions, gold and max HP reset to pre-fight values. The combat score is therefore tied to the probability of winning the run, instead of hand-set terms.

These two show that 90%+ is reachable in Slay the Spire **honestly and on desktop hardware**, given enough self-play and a run-level value.

## Decisions (coordinator, 2026-12-10)

- **No privileged critic.** The critic stays honest; the true seed is never read, even at training time.
- **No human run data.** The warm start comes from our own search labels and rl15 logs.
- **Order of work:**
  1. Facts and throughput benchmark (`rl_gap_facts_2026-12-10.md`).
  2. **Bridging step:** a run-win value W and a W-based fight-end score (Apotheosis eq. 6) in the current search, under a flag. Gates: continuation gate, then eval500.
  3. Build P0, the fast parallel trainer. Long P1 training waits for JustinoChan's go-ahead.

## Milestones (JustinoChan approved "Rebuild for scale", 2026-12-10)

| # | milestone | done when | target |
|---|---|---|---|
| M1 | facts + throughput benchmark | `rl_gap_facts_2026-12-10.md`: net-only vs K=4 vs K=8 timings, win rates, floors | Dec 10 |
| M2 | run-win value W used as the search's fight-end potion/resource term (bridging step) | W held-out AUC and calibration reported; continuation gate from Act 2 entry, then eval500 vs 257 | Dec 12 |
| M3 | **P0** fast parallel actor | ≥2,000 decisions/s on the laptop; determinism check vs the current simulator path passes | Dec 13 |
| M4 | **P1a** one entity-transformer (combat + deck), warm-started from our own data | greedy play close to our search-free level (rl15 + exi1 greedy) on 500 fresh seeds | Dec 16 |
| M5 | **P1b** self-play PPO at scale | shaped reward, boss/elite restarts, small search as teacher on a fraction of moves; first gated checkpoint via continuation gate and eval500 | Dec 20 |
| M6 | **P2** honest search on top of the new net | eval500 vs the mainline, then the Monday fresh-seed check; keep training | Dec 28 |

### Progress

- **M1 done (Dec 10):** see `rl_gap_facts_2026-12-10.md`. The K=8 row is still filling in.
- **M2 queued:** job 188, after job 186.
- **M3 (P0) done (Dec 10):** `sim/sts_vec/vecenv.cpp` is a separate pybind module, `sts_vecenv`, built in `~/sts_vec` so it never touches the running `slaythespire` module.
  - **What it does:**
    - Steps N Ironclad games in lockstep with the same action semantics as StsEnv, multithreaded with the GIL released.
    - Writes honest entity tokens straight into numpy buffers:
      - up to 200 tokens per game (type, id, sub-id, 32 features);
      - up to 128 action tokens per game, each pointing at the card, target, option or map node it uses.
    - Save/restore snapshots, with optional hidden-info resampling, for restarts.
  - **Determinism:**
    - 20 runs played by the real Python stack (rl15 + greedy exi1, floors up to 33): 6,089 logged steps replayed in lockstep with 4 threads, **0 mismatches** in floor, HP, gold, combat flag, legal-action count and outcome after every step.
    - Random-policy replays: 969 steps, 0 mismatches; lockstep with 1 and 4 threads is identical.
  - **Throughput (`vec_bench.py`):**
    - Env + encoding alone: ~190k decisions/s (random actions, 4 threads).
    - With a 6-layer, width-256 transformer (5.6M params, bf16 on the RTX 3070) choosing every action: **~6.9k decisions/s at 256 games and ~15k decisions/s at 512–1,024 games**. That is 92–96% GPU time, while the job queue was using the other cores.
    - Caveat: random-policy games die early, so their decks are small. Realistic token counts will lower this, but it stays well above the 2,000 target.

- **P1 started (Dec 10, ~01:10 PT):**
  - **Model:** `p1_model.py`, one entity transformer for combat and out-of-combat.
    - 6 fused-attention blocks, width 256, about 5.6M params.
    - Pointer action head; value head on the global token plus the mean of all tokens.
  - **Self-play PPO:** `p1_ppo.py`, run as `p1_run.sh`, auto-resuming after crashes; output in `nets/p1a`.
    - 512 games × 32 decisions per iteration; GAE γ 0.999, λ 0.95; 2 epochs, minibatch 2048, clip 0.2, entropy 0.01.
    - Shaped reward: +0.01 per floor, +0.03 per elite won, +0.15 per boss won, +1 win, −0.1 death, plus a potential-based HP fraction term.
    - Failure-weighted boss/elite restarts: 25% of new games start from a saved boss or elite entry with resampled hidden information.
    - Starts from scratch; the warm start is not ready yet.
    - About 1.6–1.9k decisions/s including training, roughly 150M a day.
  - **Warm-start data:**
    - `p1_teacher.py` logs mainline K=8 play: every move plus the search root scores.
    - Six idle-priority workers run until jobs 184–188 free the cores.
    - The BC trainer (`p1_bc.py`) replays the logs in `sts_vecenv`, so no states are stored.
  - **Dev evals:** greedy play, no search, on 500 p1-dev seeds every 90 minutes (`p1_watch.sh`, written to `nets/p1a/evals.jsonl`).
    - First eval: iteration 10, about 160k decisions, mean floor 14.4, 0 wins.
    - For comparison, the exi1 net played greedily reaches floor 23.6 and wins 3% (on the bench-selfplay seeds, not the dev seeds).
- **Dec 10 update:**
  - **From-scratch self-play (`nets/p1a`), paused at iteration ~175 (~2.9M decisions).**
    - Dev evals: iteration 10 floor 14.4; 120: 15.7; 140: 15.5; 150: 17.3; 160: 16.9. 0 wins throughout.
    - Overnight, a few games reached the 200-token cap. Every minibatch was then padded to 200 tokens and overflowed GPU memory, so iterations took 600–1,400 s.
    - Fix: minibatches are bucketed by length under a token budget (`--tok_budget`, default 120k).
    - Training BC and PPO on the 8 GB GPU at the same time thrashes memory, so the two run one after the other.
  - **BC warm start (`nets/p1bc2`):**
    - Trained on 3,228 teacher games (~1.1M decisions, mainline K=8): 9,000 iterations, ~8M states seen.
    - Validation move agreement plateaued at ~0.72. The value head overfits (validation BCE rises), so its value weight is down to 0.05.
    - **Greedy dev eval (500 p1-dev seeds, no search): 74/500 wins (14.8%), mean floor 33.0.**
    - An earlier checkpoint (~1,500 iterations) scored 28/500, floor 24.5.
  - **Self-play seeded from BC (`nets/p1b`), started Dec 10 ~16:00 PT.** Same PPO settings as p1a; dev evals every 90 minutes.
    - It forgot. Dev wins went 74 (BC) → 6, 8, 0, 0 over ~20M decisions, while mean floor stayed around 26–29.
    - Cause: BC's value head was miscalibrated for the shaped returns (critic loss ~1.6 at the start), so early advantages were noise.
    - Also, value gradients move the shared trunk: critic-only training drifted the policy (KL 0.06).
  - **Fix: `nets/p1d`, started Dec 10 ~22:25 PT.** New flags in `p1_ppo.py`, all off by default:
    - `--lr 3e-5`;
    - `--vf_warmup 30`: policy and entropy loss off for the first 30 iterations;
    - `--kl_bc 0.2`: KL(BC‖π) toward the frozen BC net, active during the warm-up too.

    | iteration | decisions | dev wins / 500 | mean floor |
    |---|---|---|---|
    | 0 (BC) | 0 | 74 | 33.0 |
    | 100 | ~1.6M | 93 | 35.4 |
    | 200 | ~3.3M | 103 | 36.3 |
    | 300 | ~4.9M | 114 | 37.2 |
    | 400 | ~6.6M | 115 | 37.2 |
    | 500 | ~8.2M | 126 (25.2%) | 37.6 |
    | 600 | ~9.8M | 114 | 37.9 |

    - Self-play now improves on BC instead of erasing it. Greedy, no search, it is near the K=8 teacher's ~29% (different seed set).
    - Numbered checkpoints are kept every 100 iterations from 600 on (`p1_keep.sh`).
- **Dec 11–12: P2, honest search on the P1 net (`p2_search.py`).**
  - **Search:**
    - In combat, the net's top M=4 moves are each tried in K determinized copies. Hidden info is resampled, never read.
    - The net plays each copy greedily to the end of the fight.
    - Score: final HP (−50 if lost) − 10 per potion used + 5·logπ.
    - Out of combat, the net plays greedily.
  - **200 dev seeds, p1d iteration 600:**

    | setup | wins / 200 | mean floor |
    |---|---|---|
    | greedy | 47 | 38.4 |
    | K=4 | 90 | 44.3 |
    | K=8 | 104 | 46.1 |

  - **eval500, p1d iteration 3300 (frozen by a latest-checkpoint rule fixed in advance), K=8/M=4:**
    - **315/500 (63.0%)** vs mainline 257/500 (51.4%) on the same seeds.
    - Flips 122/64, exact McNemar p = 3·10⁻⁵. Mean floor 47.1 vs 43.7.
    - ~26 s per game, batched 32 at a time on the GPU. The mainline takes ~490 CPU-s per game.
    - eval500 is a selection set.
  - **Pre-registered fresh-seed confirm test** (expensive-change rule; `sim/PREREG_p2_confirm.txt`), started Dec 12 08:00 PT:
    - 1000 seeds 70003 + i·1000099.
    - A = `MAINLINE_CONFIRMED.env` (job 192); B = the frozen net + K=8/M=4 search.
    - B is adopted iff it wins more games with exact McNemar p < 0.05.
  - **p1d dev evals (greedy, no search):** iteration 1920: 175; 2310: 153; 2720: 155; 3130: 169; 3390: 170 of 500.
    - Since the 60k token budget, speed is ~1,250 decisions/s.

**Rules:**
- Honest everywhere: the seed is never read, including by the critic.
- No human data.
- New scripts and flags only.
- The weekly check keeps running.
- Tweak jobs yield the cores to P1 training.

## What we are missing, in order of importance

1. **Throughput, about 1000× too low.**
   - Every decision of ours runs a 64-world search (about 0.1–1 s). They run one network forward pass per decision, batched across hundreds of games.
   - We have trained on a few million decisions in total; they used billions.
   - This is the main reason everything we try lands at ±2: our training runs are too small to learn much.
2. **One network for the whole game.** Ours is split into three parts that never learn from each other: the deck policy cannot learn what the combat player is good at, and vice versa.
3. **Entity encoding.** A transformer over cards, enemies and relics with ID embeddings. AlphaDefect's ablation: removing the IDs gave 0 wins, and removing the engine-computed card effects cost 8 points. Our flat MLP has to rediscover card identity from slot features.
4. **Failure-driven restarts.** Spend training where the agent loses. That is exactly our boss problem, and we never do it.
5. **Shaped reward and a learned critic over all decisions:** dense signal, GAE.

**What we already do well:** honest evaluation; paired gates; fresh-seed weekly checks; pre-registration.

## Plan: scale-up instead of more tweaks

### P0. Fast vectorized actor (2–3 days)

**Build:**
- Run about 256 sts_lightspeed games in one process.
- Batch their observations, run one GPU forward pass on the RTX 3070, then step all games in C++.
- No search during training.

**Target:** at least 2,000 decisions/s, about 170M per day. That is roughly a 50,000× gain over our current training rate.

**Gate:** a decisions/s benchmark, plus determinism tests.

### P1. One entity-transformer policy for combat and deck, trained with PPO (4–6 days plus training time)

**Encoder:** entities are hand, draw pile (unordered), discard, enemies with their intents, relics, potions, card rewards, shop and map. Each gets an ID embedding plus numeric features and the simulator's computed card effects (damage and block after modifiers). The encoder is a small transformer (about 6 layers, width 256).

**Action head:** scores each legal action, pointing at the card, target or reward it refers to.

**Training:**
- **Warm start** by imitation from our existing data, which already exists: about 1M honest search-labelled combat states and the rl15 deck logs. It starts near our level instead of from zero.
- **PPO with GAE.**
- **Shaped reward:** floors, elites, bosses, win, potential-based HP.
- **Restarts:** save states at act starts and before elites and bosses, and replay to them with fresh hidden randomness, sampled by recent loss rate.

**Gate:** greedy policy vs the mainline on the continuation gate, then eval500, then the weekly check.

### P2. Put search back on top (1 day)

**Idea:** use the new policy as the prior and play-out policy in our existing honest 1-ply search at test time. AlphaDefect gains 3–6 points from search on top of its policy.

**Gate:** eval500.

### Asymmetric critic: decided NO

The critic stays honest. Amber Eye and Apotheosis both reached 90%+ without a privileged critic.

## Expectations and costs

- **Cost:** about 1 week to build P0 + P1, then days of training on the laptop.
- **Expected gain:** at 100–200M decisions per day we reach their scale only after weeks, but even 1/10 of it is about 100× more learning than anything we have done. This is the only option on the table with a plausible double-digit gain.
- **Risk:** the vectorized actor and the new network are real engineering. The weekly fresh-seed check and the gates stay as the safety net.
- **Current queue meanwhile:** the c re-check and paired-run deck RL keep running. They don't block the build, which is CPU- and GPU-light until P1 training.

**Sources:**
- [AlphaDefect: Expert-Level AI for Slay the Spire 2](https://arxiv.org/html/2611.31076)
- [Zero-Search RL for Slay the Spire 2 with Failure-Driven Restarts](https://arxiv.org/html/2611.12088)
- [Gumbel MuZero: policy improvement with few simulations](https://iclr.cc/virtual/2022/poster/6418)
- [Epoch AI: AI systems improving at Slay the Spire](https://epoch.ai/publications/ai-systems-are-improving-rapidly-at-slay-the-spire-and-its-sequel)
