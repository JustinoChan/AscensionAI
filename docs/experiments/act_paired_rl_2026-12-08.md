# Deck RL with act-level paired returns (#3, built 2026-12-08)

> **Note, 2026-12-28:** every win rate on this page is a simulator result, not a real-game win rate. The simulator has [known differences from the real game](https://justinochan.github.io/AscensionAI/#known-differences).

**Why:** deck PPO saturated after rl15. It learns from whole-run returns, which give about one outcome bit per ~40 deck decisions and are very noisy.

## How it works

Runs are deterministic given the seed and the honest sample counter. For each fresh **start** (seed):
1. All **M members** replay the run **greedily** with the current policy up to the target act, so they are identical until then.
2. During that act each member **samples** the deck policy with its own sampling salt.
3. The member stops when the act ends: the act boss is beaten, or the run dies.

**Reward per member:**
- Beats the act boss: 1 + 0.5 × the HP fraction after that boss (before the next act's heal).
- Dies: 0.5 × the fraction of the act's 17 floors cleared.

**Advantage:**
- Each member's reward minus the mean reward of its own start, i.e. a paired, group-relative baseline. Paired members share everything before the act, so the comparison isolates that act's deck decisions.
- Divided by the global std, then PPO on that act's decisions only.

## Code (new scripts; flags default off)

**`honest.py`** gets two new flags, inert when unset:
- `MACRO_POLICY_SAMPLE_ACT`: sample only in that act, greedy elsewhere.
- `MACRO_POLICY_SAMPLE_SALT`: varies the sampling stream between members.

**`act_worker.py`:** plays one member and stops at the end of the act. It writes the reward JSON and a per-member policy log.

**`rl_act_train.py`:** imports `rl_macro_train.py` as a library for the scorer, PPO minibatches, log-prob and 100-game full-run validation. That file is not modified.

**`ppo_act1.sh`, round 1:**
- Starts from rl15.
- 12 iterations alternating Act 2 and Act 3.
- 32 starts × 4 members per iteration, K=16 training combat.
- Validation every 4 iterations.
- Then the usual eval500 gate (`rl_gate.sh`) against the mainline's 257, under the adoption rule.

## Smoke test

Act 1, 2 starts × 2 members, K=4, 1 iteration: it ran end to end with 4 paired members, a PPO step and validation, and members of the same start diverged (rewards 1.5 vs 0.47). The HP term was then fixed to read the HP after the act boss, because A0 heals at the act transition.
