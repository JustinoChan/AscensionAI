# Paired whole-run returns for the deck policy (plan item 1, built 2026-12-10)

**Why:** #3, act-level paired deck RL, got significantly worse with training (227 vs 257). Its per-act reward ("beat this act's boss") traded later acts for the current one.

## How it works

The pairing is kept from #3. For each fresh start, the M members:
1. replay the run greedily up to the target act;
2. sample the deck policy only during that act;
3. then **continue greedily to the end of the run**.

**Reward:** the run outcome, win + floor/50.

**Credit:** only the sampled act's decisions get the paired advantage (reward minus the start's mean, divided by the global std).
- The comparison is "same start, different act-A deck choices, whole-run result".
- That is low-variance and cannot trade later acts away.

## Code (new; flags reused from #3, default off)

- **`act_worker2.py`:** plays one member to the run end.
- **`rl_act_train2.py`:** a copy of `rl_act_train.py` that uses that worker.
- **`ppo_pair1.sh`, round 1:**
  - starts from rl15;
  - 12 iterations cycling Acts 1 / 2 / 3, 32 starts × 4 members, K=16;
  - validation every 4 iterations;
  - then the eval500 gate vs 257.

## Smoke test

Act 1, 2 × 2 members, K=4: it runs end to end, members play to the run end with whole-run rewards (0.62 / 0.44 / 0.32), and the PPO step and validation run.
