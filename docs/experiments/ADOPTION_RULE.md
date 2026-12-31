# Adoption rule: stack small wins, confirm weekly

> **Note, 2026-12-28:** every win rate in this log is a simulator result. The simulator has [known differences from the real game](https://justinochan.github.io/AscensionAI/#known-differences), and their effect hasn't been measured. "Official" and "unbiased" below refer to the choice of seeds, not to the real game.

JustinoChan decided this on 2026-11-30, replacing the earlier rule that every change needed a 1000-seed paired p<0.05.

## Cheap changes

A change is **cheap** if it adds at most about 15% to full-run eval time.

A cheap change is adopted into `sim/MAINLINE.env` when both of these hold:

1. **Fight gate.** It passes a paired held-out fight gate at p<0.25 (exact McNemar). The gate uses fresh seeds never used before, with identical starts and samples (`boss_prior_gate.py`).
2. **No harm in full runs.** Its eval500 wins, and its eval500b wins where that already ran, are at least the mainline's on the same seeds.

Cheap changes adopted this way are **unconfirmed** until the next weekly check.

## Expensive changes

An expensive change (more than about 15% extra eval time) still needs a **pre-registered fresh-seed confirmation at p<0.05**. Example: `sim_logs/PREREG_confirm.txt`.

## Weekly check (every Monday)

1. **Pre-register.** Before the run starts, log the seed formula and both configs to `sim_logs/PREREG_weekly_<date>.txt`. Each week uses a new seed formula that has never been used.
2. **Run.** Run the current **stacked** mainline (B) against the **last confirmed** mainline (A, `sim/MAINLINE_CONFIRMED.env`) on 1000 fresh seeds, paired.
3. **If B wins fewer games than A:** roll back the unconfirmed additions, newest first, and re-gate them.
4. **Otherwise:** the stack becomes the new confirmed mainline (copied to `MAINLINE_CONFIRMED.env`), and its fresh-seed win rate becomes the official number.

`weekly_trigger.sh`, called by the watchdog every 15 minutes, queues the check on Mondays from 08:00 PT. The first check is Monday 2026-12-07.

## Log

| date | change | evidence | status |
|---|---|---|---|
| 2026-11-23 | round 11 mainline (the confirmed baseline) | 1000 seeds: 466 vs 425, p=0.027 | confirmed |
| 2026-11-30 | `HONEST_GAMMA_BOSS=0.99`: boss-fight discount 0.99 at the 1-ply root, zero extra compute | boss gate 179 vs 167 of 224, p=0.012; eval500 237 vs 232; eval500b 253 vs 234; holdout 74 vs 76 (n.s.) | adopted, unconfirmed |
| 2026-11-30 | 2-ply boss search (4,16,3) + γ 0.99: expensive, about 3.4× per boss fight | decided only by the pre-registered confirm test (`PREREG_confirm.txt`, job 132) | **not adopted** (2026-12-01) |

## Results

**2026-12-01, pre-registered confirm test (job 132).** 1000 fresh seeds (80021 + i·1000039), paired:
- A, the confirmed mainline: **471/1000 (47.1%)**. This is the first unbiased win rate on never-used seeds.
- B, 2-ply (4,16,3) + γ 0.99: **495/1000 (49.5%)**.
- Flips 122/146, exact McNemar **p=0.160**.
- B scored higher, but p ≥ 0.05, so it is **not adopted**.

The gain is about the size of γ 0.99 alone (+24/1000 on eval500 + eval500b). In the MCTS gate (job 136), on fresh held-out bosses, 2-ply + γ scored below 1-ply + γ: 181 vs 198 of 236, p=0.002. So 2-ply adds nothing beyond the boss discount, which is already stacked.

**Note, 2026-12-03, POTION_VALUE=15.**
- **Screen:** PV15 won on holdout-150 under the rl11 mainline, 81 vs PV10's 74. It is not adopted on its own eval500, because round 15 was trained under PV10 and PV15 + rl15 is an untested combination.
- **Re-check:** if PV15's eval500 is at least 237 and round 15 is adopted, a paired holdout-150 compares rl15 + PV15 against rl15 + PV10 (job 157, `pv15_on_rl15.sh`). PV15 is stacked, unconfirmed, only if it is not worse there.
- **Round 16:** trains under PV10 as scripted, so the check does not delay it beyond its ~3.6 h slot.

**2026-12-03, round 15 deck policy** (cheap): eval500 257 vs 237; eval500 + eval500b 512 vs 490 on the same 1000 seeds. Adopted, unconfirmed.

**Note, 2026-12-04, continuation gate (`cont_gate.py`).** Three combat changes passed the boss-only gate but not eval500: K=128, 2-ply + γ, and MCTS. The boss gate stops at the fight's end, so it misses carry-over costs such as potions and HP.

**How the continuation gate works:** each arm plays the run exactly like the mainline until the Act 2 boss, then uses its own setting to the end of the run. Arms are paired and scored by run wins.

**Calibration** (jobs 162 and 164, weekend of 2026-12-05) on arms whose eval500 answer is already known:
- MCTS depth 3 / 40;
- K=128 boss search;
- 2-ply + γ.

If the continuation gate agrees with eval500 where the boss gate did not, it becomes the standard combat filter before eval500.

**Result, 2026-12-05: continuation-gate calibration.**

| Arm | Boss gate (fight-only) | Continuation gate (Act 2 boss → end) | eval500 |
|---|---|---|---|
| MCTS depth 40 | 181 vs 171, p=0.14 ("pass") | 67 vs 78 of 117, p=0.052 (worse) | 244 vs 257 (worse) |
| K=128 boss search | p=0.14 ("pass") | 72 vs 70 of 124, p=0.82 (no gain) | 230 vs 232 (no gain) |
| 2-ply + γ0.99 | p=0.019 ("pass") | 73 vs 70 of 124, p=0.66 (no gain) | ≈ γ alone (no gain) |

The continuation gate agreed with eval500 on all 3 arms. The fight-only boss gate was wrong on all 3.

**Rule change:** for combat changes, the continuation gate (paired, fresh seeds, p<0.25) replaces the boss-only gate as the required fight gate under the stacking rule.
- The boss gate stays as a cheap first screen and debugging tool.
- Changes that act before the Act 2 boss start the gate at Act 2 entry (`CONT_FROM_ROOM=ANY`).

**Weekly check, 2026-12-07** (job 172, pre-registered: `sim_logs/PREREG_weekly_2026-12-07.txt`). 1000 fresh seeds, 518450 + i·1000081:
- A, last confirmed (rl11, no boss γ): **439/1000 (43.9%)**.
- B, stack (rl15 + boss γ0.99): **471/1000 (47.1%)**.
- Flips 146/178, exact McNemar p=0.085.

B ≥ A, so **the stack is confirmed**: `MAINLINE_CONFIRMED.env` = rl15 + boss γ0.99 (+ PV10, exi1 prior and play-outs). The **official fresh-seed win rate is 47.1%**.

The same configuration scores 51.2% on eval500 + eval500b. Those sets were used for selection, so that figure is optimistic.

**2026-12-13, P2 pre-registered confirm test** (expensive change; `sim/PREREG_p2_confirm.txt`). 1000 fresh seeds (70003 + i·1000099), paired:
- A, the confirmed mainline (rl15 + honest K=64 + boss γ0.99 + PV10 + exi1): **488/1000 (48.8%)**.
- B, P2: one P1 entity-transformer net (p1d iteration 3300, frozen) for every decision + honest K=8/M=4 search with net play-outs, potions priced at 10: **634/1000 (63.4%)**.
- Exact McNemar **p=2.61792e-13**. Status: **adopted, confirmed** (MAINLINE_KIND=p2).
- Note: the laptop restarted mid-test; A resumed its missing seeds and B re-ran from seed 0 (see the PREREG resume note).

**Weekly check, 2026-12-14** (P2 era; pre-registered: `sim_logs/PREREG_weekly_2026-12-14.txt`). 1000 fresh seeds, paired, both arms honest K=8/M=4 search:
- A, last confirmed (P2 net p1d iteration 3300): **603/1000**.
- B, next stack (nets/p2/weekly_20261214_net_ckpt_it9100.pt): **671/1000**.
- Exact McNemar p=5.76301e-05. B >= A: **confirmed**; MAINLINE_P2_NET = nets/p2/weekly_20261214_net_ckpt_it9100.pt.

**Weekly check, 2026-12-21** (P2 era; pre-registered: `sim_logs/PREREG_weekly_2026-12-21.txt`). 1000 fresh seeds, paired, both arms honest K=8/M=4 search:
- A, last confirmed (nets/p2/weekly_20261214_net_ckpt_it9100.pt): **676/1000**.
- B, next stack (nets/p2/weekly_20261221_net_p1e3_ckpt_it62200.pt): **920/1000**.
- Exact McNemar p=4.9733e-50. B >= A: **confirmed**; MAINLINE_P2_NET = nets/p2/weekly_20261221_net_p1e3_ckpt_it62200.pt.
