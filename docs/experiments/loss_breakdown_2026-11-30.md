# Loss breakdown: round 11 mainline (2026-11-30)

**Data:** `eval500_rl11_main` + `eval500b_rl11_main`, 1000 seeds, Ironclad A0.
- Mainline: round 11 deck policy + honest K=64 1-ply search + POTION_VALUE=10 + exi1 root prior (c=5) + exi1 play-outs.
- Result: 466 wins and 534 losses (46.6%).

## Deaths by act and room

| act | boss | elite | hallway | event | total |
|---|---|---|---|---|---|
| 1 | 16 | 11 | 2 | 3 | 32 |
| 2 | 155 | 39 | 70 | 2 | 266 |
| 3 | 137 | 51 | 39 | 7 | 234 |
| other | 1 | – | – | – | 2 |
| **all** | **309 (57.9%)** | **101 (18.9%)** | **111 (20.8%)** | **12 (2.2%)** | **534** |

- Act 2 and Act 3 bosses cause 292 of 534 losses (54.7%). The earlier "about two thirds" was an overestimate.
- The Act 3 boss alone causes 137 losses (25.7%). The other 74.3% happen before that point.
- Act 2 hallway fights cause 70 losses (13.1%). That is more than every Act 1 loss combined, and more than Act 2 elites.

## Top killers

| encounter | deaths |
|---|---|
| Collector (A2 boss) | 65 |
| Awakened One (A3 boss) | 50 |
| Automaton (A2 boss) | 47 |
| Donu & Deca (A3 boss) | 44 |
| Champ (A2 boss) | 43 |
| Time Eater (A3 boss) | 43 |
| hallway, encounter not flagged | 42 |
| Giant Head (A3 elite) | 22 |
| Slavers (A2 elite) | 20 |
| Nemesis (A3 elite) | 16 |
| Reptomancer (A3 elite) | 13 |
| Gremlin Leader (A2 elite) | 11 |

The 42 hallway deaths have no encounter name because the trace does not flag the fatal hallway fight. That is a logging gap.

## Boss fights, given the run reached them

| boss | reached | won | P(win) | HP entering (won / lost) |
|---|---|---|---|---|
| Act 1 | 983 | 967 | **98.4%** | 0.91 / 0.77 |
| Act 2 | 856 | 701 | **81.9%** | 0.93 / 0.81 |
| Act 3 | 604 | 467 | **77.3%** | 0.94 / 0.86 |

Each boss, won / reached:
- Hexaghost 358/365
- Slime Boss 284/286
- Guardian 325/332
- Automaton 240/287 (83.6%)
- **Collector 212/277 (76.5%)**
- Champ 249/292 (85.3%)
- Donu & Deca 149/193 (77.2%)
- Awakened One 159/209 (76.1%)
- Time Eater 159/202 (78.7%)

## Patterns

**HP entering the boss.** Lost boss fights started with about 10 HP-percentage points less than won ones: 0.81 vs 0.93 at Act 2, 0.86 vs 0.94 at Act 3. Players enter bosses at about 0.91 HP on average, because A0 heals to full before each boss. So the loss mostly happens inside the fight, not from arriving weak.

**Potions.**
- In lost Act 2 boss fights, the player held 1.84 potions at the start and used 1.25, so about 0.6 were left unused at death.
- In lost Act 3 boss fights, the player held 1.32 and used 1.17.
- Across all losses, the player held 1.35 potions on average at the start of the fatal fight. 181 of 533 losses had none.

**Survival through the run.**
- 98.3% of runs reach the Act 1 boss and 85.6% reach the Act 2 boss.
- Only 60.4% reach the Act 3 boss: Act 2 costs 25% of runs, through the boss, hallway fights and elites.

**What this points to.** Combat at Act 2 and Act 3 bosses is still the largest single lever, 55% of losses and about 78–82% win rates. Act 2 hallway fights (13%) and Act 3 elites (10%) come next.

**Not yet analysed:**
- Deck archetype vs outcome: the logs carry deck summaries (`act2_deck`) and would support this.
- Which hallway encounters kill: the trace needs a fatal-hallway flag first.
