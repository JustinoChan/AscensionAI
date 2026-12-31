# MCTS debug (2026-12-02)

> **Note, 2026-12-28:** every win rate on this page is a simulator result, not a real-game win rate. The simulator has [known differences from the real game](https://justinochan.github.io/AscensionAI/#known-differences).

**Why:** every MCTS variant lost badly to 1-ply + γ0.99 on held-out bosses: value-net leaves, strong-player value net, and play-out leaves (45–56% vs 72–84%). All of them ended fights, even won ones, with 0.00 potions, while 1-ply kept about 0.6. Debugging was done at nice 19, alongside the queue.

## Step 1: is the tree's Python stepping the same as the C++ 1-ply evaluation?

**Tool:** `sim/mcts_debug.py`, run on 57 real Act 1 boss decision states with K=16 sampled worlds. For every legal candidate `a` and world `det_k`, it computes the child's value two ways:
- **C++ 1-ply:** `rollout_qb(state, [a], [det_k])`, the value the 1-ply search averages.
- **Python tree:** `_hload(state, det_k)`, then step `a` in Python, then the tree reward r. If the fight isn't over, add `γ · rollout_qb(after-state, [greedy], exact=True)`, which continues in the same sampled world.

**Result:** the two agree to **1e-14 on 53 of 57 states**, so the stepping, reward, discount, terminal ±50 and determinization are identical.
- The other 4 states are all late in a fight (steps 26–29). There the values differ by 4–9 points, but the argmax is the same.
- Likely cause: the `root_last` bookkeeping that `rollout_qb` receives. It is still open and will be checked separately.
- **No mechanics bug.**

## Where the potion overuse comes from

On the same 57 states, the number of times each rule picked a potion:

| choice rule | potions picked |
|---|---|
| argmax raw Q (play-outs only) | 15 |
| argmax (Q − PV10 cost) | 4 |
| live 1-ply (Q + c·log π − PV) | 5 |
| MCTS (most-visited child) | 13 |

- The PV10 cost removes most of the potion picks.
- The 1-ply root score also adds c·log π (c=5). It docks potions about 9–10 points relative to the prior's favourite card: the mean term is −9.1 on potions and −8.4 on cards, but near 0 on the top card.
- MCTS picks by visit count. It charges PV inside paths, but its final choice has **no c·log π root term**, so it behaves like raw Q.
- Together with noisy leaf values, this makes it play potions far more than 1-ply. That is consistent with the "0.00 potions left" seen in every MCTS gate.

## Bug found and fixed: depth-capped paths

In `_mcts_value`, a simulation that hit `HONEST_MCTS_DEPTH` without reaching an unexpanded node got a leaf value of **0**: no value-net or play-out evaluation. At the default depth 40 this was rare. It would have broken any shallow-depth test.

**Fixed:** a capped path now evaluates its leaf the same way an expansion does (`leaf_eval`).

## New flag (default off)

`HONEST_MCTS_ROOTSEL=1`: the final root choice becomes the 1-ply root score over visited children, **mean return (PV already charged in-path) + c·log π**, instead of visit count.

## Step 2: depth and selection (running)

**Tool:** `sim/mcts_debug2.py`. On real Act 1 boss states, it compares these choices against the live 1-ply choice and measures each one's potion-pick rate:
- 1-ply again with different sampled worlds, as the noise ceiling for agreement;
- degenerate MCTS: depth 1, root-score selection, 1 play-out per leaf, 1 + n·K simulations;
- MCTS at depth 40 with root-score selection;
- MCTS at depth 40 with visit-count selection.

Results will be added below. No gates until the degenerate case agrees with 1-ply at about the 1-ply-vs-1-ply noise level.

### Results (191 Act 1 boss decision states)

| choice | agreement with live 1-ply | potion picks |
|---|---|---|
| 1-ply, different worlds (noise ceiling) | 141/191 (74%) | 3 |
| degenerate MCTS (depth 1, root-score selection) | 129/191 (68%) | 13 |
| degenerate + 1-ply root top-K pruning (`HONEST_MCTS_TOPK`) | 131/191 (69%) | 11 |
| MCTS depth 40, root-score selection | 122/191 (64%) | 32 |
| MCTS depth 40, visit selection | 120/191 (63%) | 34 |
| live 1-ply | n/a | 7 |

**The degenerate case matches 1-ply to within noise.** Its agreement is 69% against a 74% ceiling. Its potion picks (11) sit near the 1-ply range: two 1-ply runs on the same states picked 3 and 7. Root top-K pruning rarely binds in these fights (n ≤ 6 most of the time), so it barely changes anything.

**Potion overuse appears once the tree goes deeper.** Picks jump from 11 at depth 1 to 32–34 at depth 40, and the selection rule hardly matters.

**Reading.** Below the root, the tree picks moves by PUCT on raw returns. There is no c·log π term there, and the leaf play-outs give no value to holding a potion. So deeper paths credit drinking now over keeping a potion, and the root inherits that bias. This is a design gap, not a coding bug.

### Depth sweep (debug v4, 123 Act 1 boss states)

Settings: 200 simulations × 4 play-outs, root-score selection, 1-ply root top-K pruning. The run was cut at 123 states when the session restarted.

| choice | agreement with live 1-ply | potion picks |
|---|---|---|
| 1-ply, different worlds (noise ceiling) | 80% | 2 |
| live 1-ply | n/a | 6 |
| MCTS depth 1 | 74% | 16 |
| MCTS depth 2 | 73% | 16 |
| MCTS depth 3 | 72% | 17 |
| MCTS depth 40 | 72% | 17 |
| depth 3 + c·log π at every node | 72% | 17 |
| depth 40 + c·log π at every node | 71% | 19 |

**This corrects the earlier reading.** With 200 simulations the potion excess is already there at **depth 1**. Depth and the node prior barely change it, so depth is not the cause.

**The cause is uneven root visits plus max-of-means selection, a winner's curse.**
- PUCT gives low-prior children (potions) few visits.
- Picking the child with the best mean favours children whose few samples happened to come out lucky.
- 1-ply instead gives every candidate the same K samples.
- The earlier degenerate run used 1 + n·K simulations with a huge c_puct, so its visits were more even. That fits it showing fewer extra potions (11–13).

**Status: not gate-ready.**

**Next fix:** give the root children equal visits (round-robin at the root, PUCT below it), or select by a lower confidence bound. Then re-check that potion picks fall to the 1-ply level.

### Equal root visits (`HONEST_MCTS_ROOT_EQUAL`) and no potions below the root (`HONEST_MCTS_NOPOT_DEEP`)

Measured on the same 123 states, for each tree variant: agreement with live 1-ply, and potion picks.

**Reference rows:**
- 1-ply in different worlds (the noise ceiling): 80% agreement, 2 potion picks.
- Live 1-ply: 6 potion picks.

**Equal root visits only:**

| depth | agreement with live 1-ply | potion picks |
|---|---|---|
| 1 | 80% | 1 |
| 2 | 71% | 5 |
| 3 | 70% | 8 |
| 40 | 65% | 23 |

**Equal root visits + no potions below the root:**

| depth | agreement with live 1-ply | potion picks |
|---|---|---|
| 2 | 76% | 3 |
| 3 | 78% | 3 |
| 40 | 74% | 9 |

**What the two fixes do:**
- Equal root visits remove the winner's curse. At depth 1 the tree now matches 1-ply exactly at the noise ceiling.
- Banning potion moves below the root removes most of the remaining depth-driven potion use. Without the ban, the tree drinks potions in deeper lines, and the root inherits that bias.
- With both fixes, depth 2–3 sits close to 1-ply: 76–78% agreement and 3 potion picks. Depth 40 is borderline (74% agreement, 9 potion picks).

**Status: gate-ready.** Job 158 runs a pair boss gate:
- **base:** the stacked mainline, 1-ply + γ0.99 with deck policy rl15.
- **depth 3** and **depth 40**, each with 200 simulations × 4 play-outs, equal root visits, root-score pick, root top-K and no deep potions.
- On fresh held-out Act 2 + Act 3 bosses.

### Next (debug only, no gates)

- Run depth 2, then depth 3, watching the potion rate.
- Then add the 1-ply root score (c·log π, PV with the full-belt fraction) at every tree node, not only at the root. Check that potion picks return to the 1-ply level before any boss gate.
