# AscensionAI: Project Summary

AscensionAI is a reinforcement-learning agent that plays full runs of Slay the Spire, a deck-building card game. In a C++ simulator, as Ironclad on Ascension 0, it won **92.0% of runs (920 of 1,000 fresh seeds, December 21, 2026)**, up from about 1% in early November. A win means beating the Act 3 boss.

This is not a win rate for the real game, where the agent hasn't been tested yet. The simulator has [known rule differences](https://justinochan.github.io/AscensionAI/#known-differences), some in the agent's favor and some against it, and a corrected simulator figure will follow.

One transformer makes every decision. It was trained by self-play on a vectorized C++ simulator, on one laptop GPU, and a search tests its best moves in fights. The search never reads the game's seed.

## What Was Hard

| Problem | What was done |
|---|---|
| Early results were too good | The first search agents replayed the true seed, so they knew future draws. The search was rebuilt to sample hidden information instead, older results were labelled "clairvoyant", and the win rate restarted near 1%. |
| Search was slow | Native C++ rollouts, bit-identical to the Python version and about 37 times faster each. |
| Small ideas stopped working | After 17 days stuck near 50%, the agent was rebuilt for scale: hundreds of games in lockstep, one network for every decision, and about 1,400 decisions a second while training. The new version of the simulator matched the old one (not the real game) on all 6,089 test steps. |
| Self-play erased the warm start | Wins without search fell from 74 of 500 to 0. The cause was a badly calibrated value head. A lower learning rate, critic-only warm-up steps and a pull toward the starting policy fixed it. |
| Lucky results | Since December, every confirmed win rate comes from 1,000 unused simulator seeds, with the test written down before it runs. Failed ideas are reported too. |

The [timeline](https://justinochan.github.io/AscensionAI/timeline.html) has the dated story, and the [scale-up plan](experiments/rl_scaleup_plan_2026-12-10.md) has the design. The code is in [`sim/` on the development branch](https://github.com/JustinoChan/AscensionAI/tree/claude/project-thread-p8o8l7/sim).

## The Original Live-Game Version

The first version (May and June 2026) trained on the real game, driven through ModTheSpire, Communication Mod and SpireComm.

![Live-game architecture](assets/architecture.svg)

| Area | Implementation |
|---|---|
| Training | Behavior cloning from a heuristic, then PPO with GAE, entropy control, target-KL early stopping and a behavior-cloning anchor loss. |
| Observation and actions | 717 inputs, including a count of every card in the deck, and 134 actions masked so illegal commands are never sampled. |
| Deck-building | Card removal and upgrades moved from a heuristic into the policy. The 585-input model was extended to 717 inputs without changing its behavior. |
| Distributed collection | Several game workers write checkpoint-tagged rollouts. One trainer uses fresh files and rejects stale ones. |
| Tooling | A Windows control panel launches workers, follows logs, recommends worker counts and cleans up orphaned processes. |
| Cloud | A one-shot installer ran 8 headless games on a cloud VM with no GPU, and a scheduled monitor restarted training after crashes. |

Running a modded desktop game on a headless server took some debugging. Each worker needed its own virtual display, because a shared one ran about 100 times slower. Each also needed its own Java temp folder, because parallel starts crashed. A silent out-of-memory failure had been killing workers after about 35 games.

This version plateaued near floor 14.7 with no wins, at about 90 games an hour. That is why training moved to the simulator.

| Live-game policy (150 fixed seeds) | Avg floor | Act 2 reach | Wins |
|---|---:|---:|---:|
| Heuristic | 15.78 | 26.0% | 0 |
| Behavior cloning | 12.81 | 12.0% | 0 |
| PPO | 14.70 | 18.7% | 0 |

| Tooling | Preview |
|---|---|
| Control panel | ![Control panel preview](assets/control_panel_preview.svg) |
| Worker and trainer loop | ![Worker launch demo](assets/worker_launch_demo.gif) |

## Links

- [Timeline](https://justinochan.github.io/AscensionAI/timeline.html)
- [Results dashboard](https://justinochan.github.io/AscensionAI/dashboard/)
- [Experiment reports](https://justinochan.github.io/AscensionAI/experiments/)
- [Live-game architecture](architecture.md)
- [Live-game technical writeup](AscensionAI_Technical_Writeup.md)
