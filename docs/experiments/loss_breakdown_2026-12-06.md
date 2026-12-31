# Loss breakdown: stacked mainline (2026-12-06)

> **Note, 2026-12-28:** every win rate on this page is a simulator result, not a real-game win rate. The simulator has [known differences from the real game](https://justinochan.github.io/AscensionAI/#known-differences).

**Runs compared**, Ironclad A0, eval500 + eval500b, 1000 seeds each:
- **Stacked mainline:** rl15 deck policy + honest K=64 1-ply + PV10 + exi1 root prior c=5 + exi1 play-outs + boss γ0.99. Logs: `eval500_rl15_main` + `eval500b_rl15_main`.
- **Baseline:** rl11 + the same combat without γ, from [loss_breakdown_2026-11-30](loss_breakdown_2026-11-30.md).

| | baseline (rl11) | stacked (rl15 + γ) | change |
|---|---|---|---|
| wins | 466 | **512** | +46 |
| losses | 534 | 488 | −46 |

## Deaths by act and room

| | boss | elite | hallway | event | total |
|---|---|---|---|---|---|
| Act 1 | 13 (16) | 8 (11) | 4 (2) | 1 (3) | 26 (32) |
| Act 2 | 142 (155) | 40 (39) | **59 (70)** | 2 (2) | 243 (266) |
| Act 3 | 139 (137) | 46 (51) | 33 (39) | 1 (7) | 219 (234) |
| **all** | **294 (309) = 60.2%** | **94 (101) = 19.3%** | **96 (111) = 19.7%** | 4 (12) | 488 (534) |

Numbers in brackets are the baseline. The gain came mostly from Act 2: 23 fewer deaths, split across the boss (−13) and hallway fights (−11). Act 3 deaths fell by 15, mostly elites and hallway fights. Bosses are now **60%** of losses (58% before).

## Top killers

| encounter | stacked | baseline |
|---|---|---|
| Collector (A2 boss) | 60 | 65 |
| Automaton (A2 boss) | **53** | 47 |
| Donu & Deca (A3 boss) | **48** | 44 |
| Awakened One (A3 boss) | 48 | 50 |
| Time Eater (A3 boss) | 43 | 43 |
| Champ (A2 boss) | **29** | 43 |
| hallway, encounter not flagged | 29 | 42 |
| Giant Head (A3 elite) | 18 | 22 |
| Reptomancer (A3 elite) | 18 | 13 |
| Slavers (A2 elite) | 17 | 20 |
| Gremlin Leader (A2 elite) | 14 | 11 |
| Nemesis (A3 elite) | 10 | 16 |

Champ deaths fell by a third. Automaton and Donu & Deca went up. Some of that is simply more runs reaching those bosses.

## Boss fights, given the run reached them

| boss | reached | P(win) stacked | P(win) baseline | HP entering, won / lost |
|---|---|---|---|---|
| Act 1 | 987 | 98.7% | 98.4% | 0.91 / 0.67 |
| Act 2 | 873 (856) | **83.7%** | 81.9% | 0.92 / 0.79 |
| Act 3 | **651** (604) | **78.6%** | 77.3% | 0.93 / 0.80 |

Each boss, won / reached (baseline rate in brackets):
- Automaton 234/287 = 81.5% (83.6%)
- **Collector 225/285 = 78.9%** (76.5%)
- **Champ 272/301 = 90.4%** (85.3%)
- Donu & Deca 158/206 = 76.7% (77.2%)
- Awakened One 177/225 = 78.7% (76.1%)
- Time Eater 177/220 = 80.5% (78.7%)

## Act 2 hallway deaths: 59 (was 70)

The last Act 2 hallway fight of runs that died there:

| encounter | deaths |
|---|---|
| Three Byrds | 9 |
| Centurion & Healer | 8 |
| Snake Plant | 7 |
| Snecko | 6 |
| Shelled Parasite & Fungi | 6 |
| Three Cultists | 5 |
| Chosen | 4 |
| Sentry & Sphere | 4 |

The deaths are spread over many encounters; no single hallway fight is a big target.

## Takeaways

- **Bosses are 60% of losses.** Win rates once reached are 84% at Act 2 and 79% at Act 3.
- **Five bosses each cause 43–60 deaths:** Collector, Automaton, Donu & Deca, Awakened One and Time Eater.
- **Losses happen inside the fight.** Runs enter bosses at 0.92–0.93 HP when they go on to win and 0.79–0.80 when they lose. Most of that 13-point gap reflects runs that are already weaker, not low HP alone.
- **The rest is a long tail:** hallway and elite deaths are 39% of losses, spread over many encounters.
