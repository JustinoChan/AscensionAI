# Next directions (2026-12-06)

> **Note, 2026-12-28:** every win rate on this page is a simulator result, not a real-game win rate. The simulator has [known differences from the real game](https://justinochan.github.io/AscensionAI/#known-differences).

The stacked mainline wins about **51%** (512 of 1000 on eval500 + eval500b). Monday's weekly check will give the official fresh-seed number.

## What is settled

- **Combat-net imitation has plateaued at exi1.** Six retrains, including wider nets, afterstates, fresh init and new data, all tied exi1.
- **MCTS loses in full runs.** Even after debugging it, it wins boss fights but loses runs: continuation gate 67 vs 78, eval500 244 vs 257. It spends potions and HP that later fights need.
- **Deck PPO is saturated after rl15.** Rounds 16 and 17 scored 257 and 253 against rl15's 257.
- **A longer horizon (γ 0.99) helps only at bosses.** Applied to all fights it scored 137 vs 144.
- **More boss compute does not help in full runs:** K=128 and 2-ply both failed.
- **The continuation gate is the right filter for combat changes.** It agreed with eval500 on 3 of 3 arms; the boss-only gate was wrong on all 3.

**Where losses are now** ([loss_breakdown_2026-12-06](loss_breakdown_2026-12-06.md)): bosses are 60% of losses. Five Act 2 and Act 3 bosses each cause 43–60 deaths per 1000 runs, with win rates of 77–82% once reached. Hallway and elite deaths are a long tail of about 39%.

## Ranked next steps

Ranked by expected gain per laptop-day. All are honest, flag-gated, and filtered by the continuation gate before eval500.

### 1. Noise-aware 1-ply: spend samples where decisions are close (about 1 day)

**Problem.** The 1-ply search disagrees with itself on 20–25% of boss decisions when it re-samples its worlds: two runs agreed 74–80%. Its decisions are noisy precisely where the top two moves are within the sampling error, where the median gap is about 1.2 points.

**Idea.** A two-stage root.
- Stage one: score every candidate with K=32.
- Stage two: if the best two are within about 1 standard error, re-sample just those two (or three) with a further K=96.
- Average compute stays close to K=64, unlike K=128, which spent extra samples on every decision and every candidate.

**Why it may succeed where K=128 failed:** it puts samples only where they change the decision, and its compute is cheap enough to apply in all fights. Its effects show up across a whole run, which the continuation gate can measure.

**Expected:** small to moderate, perhaps +1–3 points.
**Cost:** a small code change plus one continuation gate from Act 2 entry (about 6 h).
**Risk:** low.

### 2. Boss-specific RL priors for the five killers (about 3–4 days)

**Idea.** Per-boss policy priors trained by PPO with group-relative advantages on honest determinized boss starts. `boss_rl.py` and `boss_rl_train.py` already exist. Each prior is used **only as the root prior** in that boss fight, and the play-outs stay exi1.

**Why now.**
- Using exi1 as a root prior was our only combat-net gain: +4–5 points in full runs. The same integration with specialised nets targets the 60% of losses that are bosses.
- Earlier boss-RL (round 5b) was tried only as a play-out net (163 vs 152, n.s.). Prior integration had not been invented then.

**Gate.** Paired continuation gate from the Act 2 boss, mainline vs boss priors. Optimise against fight outcomes **including HP and potions left**, because the gate penalises carry-over.

**Expected:** moderate, perhaps +2–4 points if it works.
**Cost:** about 1 day of collection and PPO per boss group, plus gates.
**Risk:** medium. A previous boss-RL net was only neutral.

### 3. Deck RL against the known act boss (about 2–3 days)

**Idea.** The act boss is public from the start of each act. rl15 was trained on a run-level reward (floor/50 + win + 0.3 per boss). Two complementary versions:
- **(a) Readiness bonus:** a per-act reward for beating that act's boss, plus the readiness signal from round 7.
- **(b) Boss-specific opponents:** train the Act 2/3 deck-building decisions against the specific boss using the continuation-gate harness. Paired self-play from the act's start to its boss gives a lower-variance advantage than whole-run returns.

**Why.** Deck PPO plateaued under whole-run returns, which are noisy: one outcome bit per about 40 decisions. Act-level paired returns give it a denser, lower-variance signal.

**Expected:** uncertain, perhaps +1–3 points.
**Cost:** a new advantage estimator in the trainer plus one round (about 14 h) plus a gate.
**Risk:** medium.

## Not recommended now

- More combat-net imitation, in any variant.
- MCTS variants.
- Global γ changes.
- Potion-value tweaks: PV15 lost, and boss potion rules made no difference.
- Bigger fixed K.

All of these are settled as no gain.
