# AscensionAI

AscensionAI is a reinforcement-learning agent that plays **Slay the Spire**, a deck-building card game. In a C++ simulator of the game, it won **92.0% of full runs (920 of 1,000 fresh seeds, December 21, 2026)**, up from about 1% in early November.

**This is a simulator result, not a win rate for the real game.** The simulator gets some of the game's rules wrong, some in the agent's favor and some against it, and the size of the effect hasn't been measured. A corrected simulator figure will follow. See [Known Differences From The Real Game](#known-differences-from-the-real-game).

A seed fixes a run's random events, so fresh seeds are runs the agent has never seen. It plays Ironclad, one of the four characters, at Ascension 0, the base difficulty. A win means beating the Act 3 boss. The current agent hasn't been tested in the real game yet.

**[Timeline](https://justinochan.github.io/AscensionAI/timeline.html)** · [Project site](https://justinochan.github.io/AscensionAI/) · [Result log](docs/experiments/ADOPTION_RULE.md) · [Current agent's code](https://github.com/JustinoChan/AscensionAI/tree/claude/project-thread-p8o8l7/sim)

| 2026 | Agent | Win rate in the simulator | Tested on |
|---|---|---:|---|
| Nov 8 | Search in fights, with older small networks and hand-written rules | 1.2% | 500 test seeds |
| Dec 8 | Learned deck policy, combat network and search | 47.1% | 1,000 fresh seeds |
| Dec 13 | Rebuilt: one transformer with search | 63.4% | 1,000 fresh seeds |
| Dec 14 | Newer training checkpoint, same search | 67.1% | 1,000 fresh seeds |
| Dec 21 | Checkpoint from a newer training run, same search | **92.0%** | 1,000 fresh seeds |

## How The Current Agent Works

- **One network for every decision.** A transformer chooses card plays, potions, paths, rewards, shops and events.
- **Learning by playing.** It plays hundreds of games at once on one laptop GPU, in a fast version of the [`sts_lightspeed`](https://github.com/gamerpuppy/sts_lightspeed) C++ simulator, and improves with PPO, a standard reinforcement-learning method. It started from games played by the project's own earlier search agent, with no human play data.
- **Search in fights.** The network's top 4 moves are each tried in 8 sampled worlds, which are 8 guesses at what the player can't see. The network plays each one out to the end of the fight. Playing 32 games side by side, it finishes about one game every 30 seconds.
- **No peeking.** The search samples what a player can't see, such as draw order and enemy rolls. It never reads the game's seed. One known gap is the Runic Dome relic, listed under [Known Differences](#known-differences-from-the-real-game). Older results that read the seed are labelled "clairvoyant" and don't count.
- **Tested on unseen seeds.** Each weekly check fixes 1,000 unused seeds and the pass rule in writing before it runs. On December 21 the new checkpoint won 920 games and the previous agent won 676 on the same seeds, a gap far too large to be chance (exact McNemar p = 5.0e-50).

This agent's code is in [`sim/` on the development branch](https://github.com/JustinoChan/AscensionAI/tree/claude/project-thread-p8o8l7/sim). Start with `p1_model.py` (network), `p1_ppo.py` (training), `p2_search.py` (search) and `sts_vec/vecenv.cpp` (fast simulator); the README in that folder covers the older agents. `main` holds the original live-game pipeline described further down. The trained network is not in the repository.

## Known Differences From The Real Game

A check of the simulator against the real game's rules on December 28, 2026 found these differences, and there may be others. The simulator results in this repo were measured with them in place. How much they change the win rate hasn't been measured, so there is no corrected figure yet. Agents compared on the same seeds also played under the same rules, so those comparisons still hold inside the simulator.

**In the agent's favor:**

- The Awakened One boss doesn't get stronger when Power cards are played.
- If the Awakened One's last helper dies while the boss is reviving, the fight counts as won. In the real game the boss comes back for a second round. It is one of three possible final bosses, so this can end a run as a win too early.
- The Darklings' Chomp attack hits once instead of twice.
- Blood Potion heals 40% of max HP in a fight instead of 20%.
- Two events, Hypnotizing Colored Mushrooms and Mysterious Sphere, give 99 gold that the real game doesn't.
- With the Runic Dome relic, the agent still sees the enemy moves that the relic should hide.

**Against the agent:**

- About 7% of relic drops and 7% of potion drops do nothing.
- The Champ boss gains 3 Strength from its Gloat move instead of 2.
- Some cards cost too much energy: Rage and Trip cost 1 instead of 0, and upgraded Infernal Blade costs 1 instead of 0.

**No effect on these results, which are all at Ascension 0:**

- Ascension 20 can't be won yet, because the second final boss never starts.

## Where To Look

| Page | What it shows |
|---|---|
| [Timeline](https://justinochan.github.io/AscensionAI/timeline.html) | Every dated step from 0 wins in the real game to 92.0% in the simulator, including the weeks it was stuck |
| [Experiment reports](https://justinochan.github.io/AscensionAI/experiments/) | A report for each stage, with the numbers behind it |
| [Result log](docs/experiments/ADOPTION_RULE.md) | The rule for adopting a change, and every confirmed result |
| [Scale-up plan](docs/experiments/rl_scaleup_plan_2026-12-10.md) | Design of the rebuilt agent |
| [Results dashboard](https://justinochan.github.io/AscensionAI/dashboard/) | Current headline, simulator runs, and live-game training charts |
| [Project summary](https://justinochan.github.io/AscensionAI/portfolio.html) | One page on what the project does and what was hard |

For the live-game version: [architecture](https://justinochan.github.io/AscensionAI/architecture.html), [technical writeup](https://justinochan.github.io/AscensionAI/AscensionAI_Technical_Writeup.html), [scripts guide](https://justinochan.github.io/AscensionAI/scripts.html) and [demo assets](https://justinochan.github.io/AscensionAI/demo_assets.html).

## Planned Changes

| Priority | Change | What it involves |
|---|---|---|
| **Next** | Correct the simulator | Fix the [known rule differences](#known-differences-from-the-real-game) and test the current agent again, unchanged. Then retrain it on the corrected simulator and measure again |
| **Later** | Ironclad ascensions | Add the ascension level to what the agent sees, and train from low to high ascensions |
| **Later** | Silent, Defect and Watcher | Add their class logic to the simulator, test it against the real game, then train from the Ironclad agent |
| **Later** | Act 4 and the Heart | Add the optional fourth act and its boss, then check the results in the real game |

## The Original Live-Game Pipeline

The project began in November 2025 by playing the real game, through mods that let Python control it. Everything from here to the credits covers that version, which is the code on `main`. It combines behavior cloning, PPO fine-tuning, action masking, parallel rollout workers, process supervision, and fixed-seed evaluation. It never won a full run; the first wins came in June on the simulator, with a search that read the seed.

![AscensionAI live-game architecture](docs/assets/architecture.svg)

### Engineering Highlights

- **134-action masked discrete action space** covering card plays, potion use, choices, map/event decisions, proceed/leave, and no-op recovery.
- **717-dimensional observation encoder** with player state, hand cards, monster identity/intent/powers (19 per monster), relics, potions, deck profile, map lookahead, and how many of each of 132 card types are in the deck.
- **Behavior cloning warm start** from a full-game heuristic, with resumable demo collection and supervised validation metrics.
- **PPO fine-tuning** with GAE, clipped objective, entropy control, target-KL early stopping, and optional BC anchor loss.
- **Parallel rollout collection** through multiple live Slay the Spire processes writing checkpoint-tagged `.npz` trajectories.
- **Stale rollout rejection** so the trainer does not update from games produced by a policy too far behind the current checkpoint.
- **Crash recovery and process supervision** in a Windows control panel that launches workers, tails logs, stops gracefully, and sweeps orphaned game processes.
- **Deterministic seed-set evaluation** comparing heuristic, BC, and PPO policies on the same seed list.
- **Log-driven analysis** through CSV metrics, training plots, experiment reports, and a static dashboard.

### Live-Game Results (May 2026)

These numbers are from before the move to the simulator. Raw logs, rollout files, and model checkpoints stay out of git. Public experiment reports are in the [experiment registry](https://justinochan.github.io/AscensionAI/experiments/index.json).

| Result | Value |
|---|---:|
| BC supervised samples | 86,297 |
| BC final validation accuracy | 84.948% |
| Network architecture | (512, 256, 256) GELU, ~504K params |
| Observation vector | 585 dims (expanded from 530; now 717) |
| Monster power slots | 19 per monster (11 new STS1-verified powers) |
| Parallel PPO rollout games | 19,400+ |
| PPO update batches | 2,410+ |
| 200-game eval avg floor | 14.7 |
| 200-game eval boss win rate | 38.1% |
| 200-game eval elite win rate | 69.6% |
| 200-game eval Act 2+ reach rate | 20% |
| 200-game eval best run | Floor 46 (Act 3, beat 2 bosses) |
| 150-game heuristic avg floor | 15.78 |
| 150-game heuristic boss conversion | 39.0% |
| Best single run (training) | Floor 50 (Act 3) |

![Training plot snapshot](docs/assets/training_plot.png)

### System At A Glance

```
Slay the Spire instances
    -> Communication Mod / SpireComm
    -> rollout_worker.py processes
    -> rollouts_shared/*.npz with checkpoint metadata
    -> train_offline.py PPO batches
    -> models/ppo_sts.pt atomic checkpoint
    -> workers reload checkpoint
    -> eval_model.py fixed-seed comparisons
```

The strongest part of the live-game version is the complete training and evaluation system. The network was upgraded from (256, 256) Tanh to (512, 256, 256) GELU via warm transfer, doubling representational capacity without losing learned behavior. The Act 1 boss was the primary bottleneck: the agent beat the boss 38% of the time in eval but only 20% of games reached Act 2. The best single training run reached floor 50 (Act 3). The live-game version never recorded a full victory; the first wins came in June on the simulator, with a search that read the seed.

Last live-game changes: added HP-urgency-scaled rest-site heal reward to fix the agent choosing upgrades over healing at critical HP (e.g. 23 HP before Act 1 boss). Heal reward scales with `(1 - hp_before/max_hp)` so healing at 25% HP gives ~0.45 reward (beats the 0.30 upgrade reward) while healing at 75% HP gives ~0.15 (upgrade wins). The 200-game eval at 19,400+ training games shows boss win rate jumped from 21.7% to 38.1%, with 8 runs reaching floor 30+ including two Act 3 runs (floors 42 and 46). Earlier changes included 585-d observation expansion with 19 monster power slots, upgrade reward (+0.30), and boss-specific reward shaping.

### Architecture

```
STS Game  <-->  Communication Mod  <-->  Python Agent (stdin/stdout)
                                              |
                                     obs_encoder (717-d vector)
                                     sts_gym_env (134 discrete actions)
                                     PPOTrainer (Actor-Critic MLP)
```

- **Decision screens** (combat, events, card rewards, card removal and upgrades, rest, boss relics, map pathing) are handled by the RL policy network
- **Screen plumbing** (combat rewards, shops, chests, other card grids, command-error recovery) is auto-handled with fallback logic for edge cases such as full potions, boss relics, map transitions, card matching events, and empty choice lists
- The observation encoder captures player state, hand cards, monster identity/behavior/intent/powers, screen context, and map path lookahead
- Action masking ensures only legal actions are chosen
- The Python side exposes the game as a Gymnasium-compatible environment, while Communication Mod handles the live STS process bridge

#### Training Pipeline

1. **Behavior Cloning (BC)** — a heuristic plays games while the neural network learns to imitate via cross-entropy loss
2. **PPO Fine-Tuning** — the BC-initialized policy improves through online RL with conservative entropy, KL checks, and a small BC anchor loss to reduce policy drift
3. **Parallel Scaling** — multiple game instances collect rollouts independently; an offline trainer merges and updates the shared model

The `train_bc_ppo.py` script runs steps 1 and 2 end-to-end in a single session.

#### Monster Knowledge Base

The observation encoder includes a built-in database of all **66 STS monsters** (sourced from spire-archive.com), giving the agent immediate knowledge of each enemy it faces. Per monster slot, the encoder provides:

- **Identity embedding** (8 dims) — unique fingerprint per monster so the network can distinguish enemies
- **Move history** (3 dims) — current, last, and second-last move IDs to help predict attack patterns
- **Behavioral flags** (7 dims) — pre-computed traits: enrages on skills, splits at low HP, scales strength, multi-attacker, retaliates, escapes, spawns minions

This means the agent doesn't need thousands of games to rediscover that Gremlin Nob punishes skill cards or that Cultist gains strength every turn — it knows from the first encounter.

### Prerequisites

1. **Slay the Spire** (Steam)
2. **Mod the Spire** — [GitHub](https://github.com/kiooeht/ModTheSpire)
3. **BaseMod** — [GitHub](https://github.com/daviscook477/BaseMod)
4. **Communication Mod** — [GitHub](https://github.com/ForgottenArbiter/CommunicationMod)
5. **Super Fast Mode** (recommended) — [GitHub](https://github.com/Skrelpoid/SuperFastMode) — raises the in-game speed cap well beyond vanilla Fast Mode
6. **Python 3.10+**

AscensionAI is primarily developed and documented for **Windows** — the GUI launcher, PowerShell helper, Steam/ModTheSpire process handling, and `%LOCALAPPDATA%` CommunicationMod config paths assume a Windows setup. A **headless Linux path** for cloud training also exists under `vm/` (see [Cloud / Headless Deployment](#cloud--headless-deployment-gcp)); it runs the same workers and trainer on a GPU-less server via Xvfb.

Enable **Fast Mode** in STS game settings (Settings → Fast Mode ON). If you install Super Fast Mode, push the speed slider to 200%+ in its mod config — this alone can 2-3× training throughput on top of Fast Mode.

### Installation

```bash
git clone https://github.com/JustinoChan/AscensionAI.git
cd AscensionAI

python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\activate

pip install -r requirements.txt
pip install -e external/spirecomm
```

For AMD Radeon GPU trainer support on Windows, create the venv with Python 3.12 and install the ROCm wheels before the base requirements:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip wheel setuptools
.\.venv\Scripts\python.exe -m pip install -r requirements-rocm-windows.txt
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e external\spirecomm
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.version.hip); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no gpu')"
```

ROCm PyTorch still uses torch's `cuda` device name/API, so `torch.cuda.is_available() == True` is expected on a working AMD install.

Check the install with the unit tests, which don't need the game:

```bash
python -m unittest discover -s tests
```

### Quick Start

The easiest way to use AscensionAI is through the **Control Panel** GUI:

```
Double-click AscensionAI.pyw
```

Or from a terminal:

```bash
python AscensionAI.pyw
```

The control panel detects your hardware, recommends how many STS instances to run, and lets you start/stop training with one click. Live log output from all workers and the trainer is displayed in tabbed panels. It also exposes the BC game count, PPO game count, entropy coefficient, and a verbose logging toggle so long warm-up or overnight sessions can be inspected without editing scripts.

#### Control Panel modes

| Mode | What it does |
|------|-------------|
| **Parallel Workers** | Multiple STS instances collecting rollouts + offline trainer |
| **Collect Rollouts (No Training)** | Multiple STS instances that only write `.npz` rollouts — no local training. For collaborators contributing data to someone else's trainer. |
| **Consume Rollouts (Trainer Only)** | The offline trainer alone, working through rollouts already in `rollouts_shared/` |
| **Single-Instance Training** | One STS instance running PPO training |
| **BC → PPO (End-to-End)** | Behavior cloning warm-start then PPO fine-tuning in one session |
| **Behavior Cloning** | Heuristic plays demonstration games, network learns to imitate |
| **BC Demo Collection** | Heuristic plays games and saves demonstrations, without training |
| **BC Train From Demos** | Trains the network on saved demonstrations, without the game |
| **Evaluation (Greedy)** | Run games with the trained model (no exploration, no updates) |
| **Evaluate on Seed Set** | Fixed-seed evaluation with resumable progress. Runs the current PPO model by default; choose "Full comparison" for heuristic, BC, and PPO back-to-back |
| **Game Logger (Passive)** | Record game states while you play manually |
| **Play Game (No AI)** | Launch STS without any AI command — play normally or configure mods |

#### Recommended workflow

1. **BC → PPO** — select "BC → PPO (End-to-End)" mode and click Start. The Control Panel default is 400 BC games for a sturdier fresh baseline before parallel PPO.
2. **Parallel Workers** — once you have a baseline model, switch to "Parallel Workers" for faster training. Multiple STS instances collect experience while an offline trainer updates the model.
3. **Evaluation** — select "Evaluation (Greedy)" to benchmark your model without exploration noise.

For controlled comparisons, generate a fixed seed file and evaluate the heuristic, BC checkpoint, and PPO checkpoint on the same seeds:

```powershell
python scripts\make_eval_seeds.py --count 200 --out seeds\eval_200.txt
python scripts\eval_model.py --policy heuristic --games 200 --seed-file seeds\eval_200.txt --run-tag heuristic_200
python scripts\eval_model.py --model models\ppo_sts_bc.pt --games 200 --seed-file seeds\eval_200.txt --run-tag bc_200
python scripts\eval_model.py --model models\ppo_sts.pt --games 200 --seed-file seeds\eval_200.txt --run-tag ppo_200 --top-actions 5
```

During a healthy first run, you should see live output in the Control Panel tabs, new log files appear under `logs/`, and the trained checkpoint saved to `models/ppo_sts.pt`.

The progress panel keeps the current PPO run and the latest BC baseline separate. `training_stats.csv` can be archived for fresh PPO charts without losing the BC floor/sample summary in `bc_stats.csv`.

#### Long-running reliability

AscensionAI is designed to run multiple live STS instances for many hours, but modded STS can still crash or expose awkward intermediate screens. The launcher and screen handler include guardrails for the common stuck states:

- **Worker relaunch** — parallel workers are monitored and relaunched through ModTheSpire if an instance exits unexpectedly.
- **Restart STS Every N Games** — optional periodic restart of STS processes to reclaim leaked memory (STS can grow to 7 GB+ over long sessions). Workers exit cleanly without writing done markers; the GUI relaunches them with adjusted game targets. Available for worker, collect, and eval set modes.
- **Reward screens** — combat reward, card reward, boss relic, chest, and map transitions are guarded against reopen loops.
- **Boss relics** — boss relic choices are treated as mandatory; the action mask suppresses leave/proceed while relic choices are available.
- **Events** — event choices use CommunicationMod's real `choice_index`, which matters for events with disabled or hidden options.
- **Card grids** — grid confirmations, hand-selection screens, and Match and Keep avoid repeated invalid selections.
- **Shops** — each shop room is entered once per floor so canceling out of the shop does not bounce back into it forever.
- **BC progress checkpoints** — BC-only and BC → PPO save demo progress after every completed BC game to `models/ppo_sts_bc_progress.npz` by default. If STS crashes at game 145/150, restart the same mode and it resumes from the saved completed-game count. Use `--no-resume-bc` or delete that progress file for a fully fresh BC run.
- **Command errors** — rejected commands recover through a conservative state/choose fallback instead of repeatedly sending invalid no-ops.

For the first long run after a patch, enable **Verbose Logs** in the Control Panel. It passes `--verbose` to every launch mode and also sets CommunicationMod `verbose=true`, producing step-by-step logs for BC, PPO, workers, evaluation, and passive logging.

#### Stopping a run

The Control Panel offers two ways to stop:

- **Stop Now** — immediately kills the trainer and every STS instance. Use this if something is wrong or you need the machine back fast. In-flight games are discarded.
- **Finish && Stop** — graceful shutdown. Each worker is closed individually the moment its current game ends, so the first finisher doesn't sit idle waiting for the slowest one. The trainer keeps running until the last worker is done so its data still gets used.

Both buttons also sweep for orphaned `java.exe` processes belonging to STS — the ModTheSpire launcher detaches the real JVM, so a naive `taskkill` on the launcher PID would otherwise leave game windows behind.

#### Collaborating — pooling data across multiple machines

Multiple people can contribute rollouts to a single shared model:

1. The **main trainer** sends their current `models/ppo_sts.pt` to each collaborator so everyone plays with the same policy.
2. **Collaborators** open the Control Panel, select **"Collect Rollouts (No Training)"**, and run some sessions. Rollouts accumulate in `rollouts_shared/` and are never consumed locally.
3. When done, collaborators zip their `rollouts_shared/` folder and send it to the main trainer.
4. The **main trainer** extracts the zip into their own `rollouts_shared/` (files merge cleanly — filenames embed a Unix timestamp so no collisions) and runs any training mode. The offline trainer consumes every `.npz` regardless of origin.
5. The updated `.pt` is shared back for the next round.

### Optimizing Training Speed

Training an RL agent on Slay the Spire is compute-bound by real-time game simulation — each game takes minutes, and PPO typically needs thousands of games to converge. The project ships with several optimizations; here's how to get the most out of your setup:

#### In-game speedups (biggest wins)

- **Fast Mode** (Settings → Fast Mode ON) — skips most combat animations.
- **Super Fast Mode** mod — [github.com/Skrelpoid/SuperFastMode](https://github.com/Skrelpoid/SuperFastMode) — adds a game-speed slider. Running at 200–250% stacks on top of Fast Mode for a 2-3× throughput gain.
- **Minimize the STS windows** during training — the engine often runs faster when it doesn't have to render.

#### Training hyperparameters (already applied by default)

- **Batched PPO updates** — the trainer accumulates 4 games of transitions per gradient update (`--games-per-update 4`). Larger batches mean less noisy gradients and less time spent blocked on updates. Raise to `8` if you have plenty of memory; drop to `2` for faster feedback during debugging.
- **4 PPO epochs per update** — down from a conservative 10. Each update trains ~2.5× faster with minimal quality loss.
- **Conservative post-BC exploration defaults** — the Control Panel and offline trainer now default to entropy `0.001` for PPO fine-tuning. This protects the behavior-cloned prior when advantages are noisy: recent runs showed entropy rising steadily while reward, floor, and win rate stayed flat, which means the entropy bonus was the most consistent actor gradient. Raise toward `0.005` only if entropy collapses too early; treat `0.01+` as an explicit exploration experiment.
- **PPO drift guardrails** — PPO updates log `approx_kl`, `clip_fraction`, `explained_variance`, advantage stats, invalid actions, chosen-action probability, and BC anchor loss. Updates stop PPO epochs early when KL exceeds the target, and BC demos are kept as a small imitation anchor during PPO.
- **Rollout freshness checks** — parallel rollouts include checkpoint/update metadata. The offline trainer rejects stale or legacy rollout files by default so old games do not poison a newer checkpoint.

#### Scaling with hardware

- **Parallel Workers** — the Control Panel auto-detects RAM/CPU and recommends a worker count. If CPU usage stays under 70% during training, bump workers manually for roughly linear throughput.
- **GPU Trainer** — with a ROCm-enabled AMD or CUDA-enabled NVIDIA PyTorch build, the offline trainer can run PPO updates on GPU. Live STS workers remain CPU-bound, so this mainly reduces trainer update overhead.
- **Multiple machines** — see the Collaborating section. A secondary machine running "Collect Rollouts (No Training)" adds rollout data at zero cost to the main trainer's responsiveness.

#### What's NOT worth optimizing

- **GPU rollout workers** — the live STS Java instances and CommunicationMod bridge are still CPU-bound. GPU support only helps the offline PPO trainer, not the game simulation load.
- **STS graphics settings** — animations are the bottleneck, not rendering quality. Leave graphics on whatever is stable.

### Cloud / Headless Deployment (GCP)

The training stack also runs **headless on a Linux cloud VM**, with no GPU and no display, so an overnight 8-worker run can happen on a spot instance instead of tying up a desktop. The deployment target was a **GCP `c3-standard-22` spot VM** (22 vCPU, 88 GB RAM, modern Intel Sapphire Rapids cores), retired in July 2026 when training moved to the simulator. The scripts are still under `vm/`:

| Script | Role |
|---|---|
| `vm/install.sh` | One-shot, idempotent installer for a fresh Ubuntu 22.04 VM (Java 8, Xvfb, OpenAL, Python venv + torch, directory layout, validation). |
| `vm/run_training.sh` | Launches N headless STS workers + the offline trainer; each worker gets its own Xvfb display and JVM tmpdir, and restarts every 25 games to reclaim memory. |
| `vm/run_eval.sh` | Headless fixed-seed evaluation (single or multi-instance). |
| `vm/stop.sh` | Graceful stop + orphan sweep. |
| `vm/sync.ps1` / `vm/sync.sh` | Push code/model/seeds to the VM and pull model/logs back (gcloud or rsync). |
| `vm/quickstart.sh` | Printable cheat-sheet: VM creation, spot recovery, daily workflow, cost. |

```bash
# On a fresh VM (after pushing vm/ + scripts/ + external/):
bash vm/install.sh
# Copy the Steam game files into ~/ascension/game/, push your model, then:
./vm/run_training.sh --workers 8 --hours 12
```

Sizing rule of thumb: each STS worker consumes ~2 vCPU (game loop) + ~0.7 vCPU (Python policy/IO), so 8 workers is the sweet spot on 22 vCPUs — more just adds contention. Spot pricing is ~$0.19/hr, and with `--instance-termination-action=STOP` a preemption stops the VM (disk preserved) rather than deleting it, so training resumes after a `start` + relaunch.

#### Headless engineering challenges (and fixes)

Getting a GUI-bound, mod-loaded desktop game to run reliably across many instances on a headless server surfaced a series of non-obvious failures. Each fix is baked into the `vm/` scripts:

| Challenge | Symptom | Fix |
|---|---|---|
| **No GPU / no display** | LWJGL can't open an OpenGL context | Per-worker **Xvfb** virtual display + software GL (`LIBGL_ALWAYS_SOFTWARE=1`, `allowSoftwareOpenGL=true`). |
| **Display contention** | Multiple instances on one shared display ran ~100× slower | Give **each worker its own Xvfb display** — OpenGL serializes across windows on a shared X server. |
| **Native-lib extraction race** | Random SIGSEGV crashes when several JVMs started together | Per-worker `-Djava.io.tmpdir` so LWJGL natives don't collide during extraction. |
| **Wrong Java** | Mods silently fail to load on Java 17+ | Pin **Java 8** (`update-alternatives`); ModTheSpire/BaseMod need the 8-era module model. |
| **Headless audio** | Instances crash at startup on `libopenal.so.1` | Install `libopenal1` and point LWJGL at it via `-Dorg.lwjgl.openal.libname`. |
| **CommunicationMod READY timeout** | Worker killed within 10 s of launch | Signal `ready` on stdout **before** the heavy `import torch` (which alone exceeds the 10 s window). |
| **JVM heap OOM** | Workers died silently after ~35 games, dragging throughput down | Raise heap to `-Xmx2048m` and restart each worker every 25 games. |
| **Shared config dir** | CommunicationMod ignores `XDG_CONFIG_HOME`, so all workers read one config | Default each worker's `--id` to its PID so per-process logs/rollouts stay isolated. |
| **Spot preemption** | VM reclaimed mid-run | `--instance-termination-action=STOP` preserves the disk; a monitor restarts training on the next boot. |

### Command-Line Alternative

If you prefer the terminal, use `launch_workers.ps1`:

| Command | What it does |
|---------|-------------|
| `.\launch_workers.ps1 -Mode bc-ppo` | BC warm-start → PPO fine-tuning (recommended first run) |
| `.\launch_workers.ps1 -Mode bc-ppo -BCGames 200` | Same, with 200 BC games |
| `.\launch_workers.ps1 -Mode train` | 1 STS instance running PPO training |
| `.\launch_workers.ps1` | 3 parallel rollout workers (default) |
| `.\launch_workers.ps1 -NumWorkers 4` | 4 parallel rollout workers |
| `.\launch_workers.ps1 -Mode eval -Games 30` | 30-game greedy evaluation |
| `.\launch_workers.ps1 -Mode eval -Games 200 -SeedFile seeds\eval_200.txt -TopActions 5` | Fixed-seed eval with top-action logging |
| `.\launch_workers.ps1 -Mode eval -Games 200 -SeedFile seeds\eval_200.txt -HeuristicEval` | Fixed-seed heuristic baseline |
| `.\launch_workers.ps1 -Mode logger` | Passive game state recorder |

For parallel mode, start the offline trainer in a separate terminal:

```powershell
python scripts\train_offline.py --model models\ppo_sts.pt --data rollouts_shared --delete-consumed --ent-coef 0.001 --clip 0.15 --target-kl 0.03
```

### Manual Configuration

If you prefer not to use the launcher, edit the CommunicationMod config directly:

**Config path:** `%LOCALAPPDATA%\ModTheSpire\CommunicationMod\config.properties`

#### BC → PPO end-to-end

```properties
command=C\:/AscensionAI/.venv/Scripts/python.exe C\:/AscensionAI/scripts/train_bc_ppo.py --bc-games 150 --ppo-games 200 --save models/ppo_sts.pt --ent-start 0.001 --ent-end 0.001 --target-kl 0.03
```

#### Single-instance PPO training

```properties
command=C\:/AscensionAI/.venv/Scripts/python.exe C\:/AscensionAI/scripts/train_ppo.py --save models/ppo_sts.pt --resume models/ppo_sts.pt --save-every 5 --ent-coef 0.001 --target-kl 0.03
```

#### Behavior cloning only

```properties
command=C\:/AscensionAI/.venv/Scripts/python.exe C\:/AscensionAI/scripts/behavior_clone.py --games 150 --save models/ppo_sts_bc.pt
```

#### Parallel rollout workers

For each STS instance, set a unique `--id`:

```properties
command=C\:/AscensionAI/.venv/Scripts/python.exe C\:/AscensionAI/scripts/rollout_worker.py --model models/ppo_sts.pt --out rollouts_shared --id 1
```

Then run the offline trainer separately:

```bash
python scripts/train_offline.py --model models/ppo_sts.pt --data rollouts_shared --delete-consumed --ent-coef 0.001 --clip 0.15 --target-kl 0.03
```

Append `--verbose` to any manual command when you want step-by-step decision logging.

### Log Files

Logs are written to the `logs/` directory, except evaluation logs, which go to `Eval/`:

When **Verbose Logs** is enabled in the Control Panel, or when a script is launched with `--verbose`, these files include detailed per-step screen names, choices, selected actions, masks, rollout loading, and recovery events.

| Log file | Source |
|----------|--------|
| `logs/train_bc_ppo_debug.log` | `train_bc_ppo.py` — BC + PPO end-to-end progress |
| `logs/train_debug.log` | `train_ppo.py` — PPO-only training progress |
| `logs/bc_debug.log` | `behavior_clone.py` — demo collection + supervised training |
| `logs/worker_N_debug.log` | `rollout_worker.py` — per-worker game progress |
| `logs/train_offline_debug.log` | `train_offline.py` — offline PPO update stats |
| `Eval/eval_debug.log` | `eval_model.py` — evaluation results |
| `logs/game_logger_debug.log` | `game_logger.py` — passive game state logging |
| `logs/bug_debug.log` | Stuck-state detection dumps for debugging freezes |
| `logs/control_panel_debug.log` | `AscensionAI.pyw` — GUI launch, process PIDs, kill results, errors |
| `logs/training_stats.csv` | Per-game training metrics (floor, HP, reward, loss, elite/boss stats) |
| `logs/bc_stats.csv` | Latest behavior-cloning baseline metrics (floor, samples, skipped samples, elite/boss stats) |
| `logs/fight_stats.csv` | Per-fight elite and boss encounter details (monsters, HP before/after, win/loss, terminal loss handling) |
| `logs/elite_stats.csv` | Legacy per-fight elite/boss log kept for older tooling compatibility |

Training stats can be visualized with:

```bash
python scripts/plot_training.py --save logs/training_plot.png
```

Reward shaping can be sanity-checked against outcomes with:

```powershell
python scripts\analyze_training_rewards.py --csv logs\training_stats.csv
```

### Current Limitations

- The pipeline targets **Ironclad** only.
- The setup in this README trains on the live game through CommunicationMod. The current agent trains on a headless simulator, which these steps don't cover.
- The RL policy controls all strategic decisions (combat, card rewards, card removal and upgrades, rest sites, map pathing, boss relics, events). Shop purchases and mechanical screens (chests, confirms) remain heuristic.
- The README examples assume a local Windows install at `C:/AscensionAI`; adjust paths if your clone lives elsewhere.

### Project Structure

```
AscensionAI/
├── AscensionAI.pyw           # Control Panel GUI (double-click to launch)
├── launch_workers.ps1        # CLI launcher alternative (PowerShell)
├── scripts/
│   ├── train_bc_ppo.py       # End-to-end BC warm-start → PPO fine-tuning
│   ├── train_ppo.py          # Single-instance PPO training
│   ├── behavior_clone.py     # Heuristic imitation pre-training
│   ├── rollout_worker.py     # Parallel rollout collector (per STS instance)
│   ├── train_offline.py      # Offline PPO trainer for parallel workers
│   ├── ppo_model.py          # PPOTrainer & GameBuffer (shared by all scripts)
│   ├── obs_encoder.py        # Game state → 717-d vector (with monster knowledge base)
│   ├── sts_gym_env.py        # Action space (134 actions), masking, rewards
│   ├── screen_handler.py     # Shared non-combat screen handler (heuristic + RL delegation)
│   ├── game_data.py          # Card, relic, and potion databases for the encoder
│   ├── eval_model.py         # Greedy/fixed-seed evaluation harness
│   ├── make_eval_seeds.py    # Deterministic seed-list generator
│   ├── analyze_training_rewards.py # Reward/outcome correlation report
│   ├── fight_tracker.py      # Elite and boss fight tracking
│   ├── training_stats_schema.py # Shared training_stats.csv columns
│   ├── compact_fight_detail.py # Keeps the per-fight log from growing without limit
│   ├── spirecomm_patches.py  # Runtime fixes for SpireComm (library left untouched)
│   ├── game_logger.py        # Passive game state recorder
│   ├── plot_training.py      # Training stats visualization
│   ├── bc_stats.py           # Behavior-cloning baseline CSV writer
│   └── analyze_trace.py      # Game logger trace analyzer
├── tests/                    # Unit tests for event choices and training state
├── logs/                     # Debug logs, training stats, stuck-state dumps
├── seeds/                    # Fixed seed lists for controlled evaluation
├── docs/                     # Public docs, reports, dashboard, assets
│   ├── experiments/          # Reproducible BC/PPO/evaluation reports + registry
│   ├── dashboard/            # Static results dashboard
│   ├── assets/               # Architecture diagram and public-safe visuals
│   ├── architecture.md       # Distributed trainer/worker system story
│   ├── portfolio.md          # One-page project summary
│   ├── demo_assets.md        # Public asset inventory and copyright notes
│   └── resume_portfolio.md   # Portfolio summary and resume bullets
├── external/
│   └── spirecomm/            # SpireComm library (Communication Mod protocol)
├── vm/                       # Headless cloud training (GCP spot VM)
│   ├── install.sh            # One-shot Ubuntu installer (Java 8, Xvfb, venv, validation)
│   ├── run_training.sh       # N headless STS workers + offline trainer
│   ├── run_eval.sh           # Headless fixed-seed evaluation
│   ├── run_eval_parallel.sh  # Documented dead end; use run_eval.sh
│   ├── collect_bc.sh         # Headless demonstration collection
│   ├── monitor.sh            # Restarts training after a crash (cron)
│   ├── stop.sh               # Graceful stop + orphan sweep
│   ├── sync.ps1 / sync.sh    # Push/pull code, model, logs to/from the VM
│   └── quickstart.sh         # VM creation, spot recovery, and workflow cheat-sheet
├── requirements.txt
├── LICENSE
└── README.md
```

### How It Works

1. **Observation encoding** (`obs_encoder.py`): Converts the full game state into a 717-float vector covering player stats, hand cards, monster identity/behavior/intents/powers (19 power slots per monster), screen context, relic/potion inventories, deck profile, map path lookahead, and a 132-card deck count. Includes a database of all 66 STS monsters with behavioral flags (enrages on skills, splits, scales strength, multi-hit, retaliates, escapes, spawns minions) and a unique identity embedding per monster. Map encoding uses BFS lookahead to provide elite/rest/combat density for each path choice.

2. **Action space** (`sts_gym_env.py`): 134 discrete actions covering targeted/untargeted card plays (50+10), end turn, targeted/untargeted potions (25+5), choice selection (40), proceed, leave, and no-op. Illegal actions are masked out per game state.

3. **Reward shaping** (`sts_gym_env.py`): Dense per-step rewards for gold, relics, max HP, HP-scaled floor progression, combat damage, card management, elite win bonus (+4.0), boss kill rewards (scaled by HP preserved), rest-site upgrade reward (+0.30), HP-urgency-scaled heal reward (+0.025/hp scaled by missing HP%), and act advancement — plus stronger survival incentives (+60 victory, -25 defeat, and higher HP-loss penalty). Urgent targets such as daggers, Gremlin Wizard, Red/Blue Slaver, Gremlin Nob, Book of Stabbing, Exploder, and minion-spawner bosses receive extra damage/kill rewards to teach healthier target priority. Boss-specific shaping penalizes Guardian Sharp Hide attacks and rewards offensive-mode damage, penalizes Hexaghost big hits and Champ enraged damage.

   **Combat analytics**: Elite and boss fight outcomes are tracked per-game in `training_stats.csv` and per-fight in `fight_stats.csv`, including which monsters were fought, HP before/after, win/loss, and whether the fight ended through a terminal death state. The Control Panel progress panel shows aggregate elite and boss win rates from the per-fight log.

4. **Behavior cloning** (`behavior_clone.py`): A hand-coded heuristic plays full games covering every decision surface. The neural network trains on these demonstrations via cross-entropy loss to get a reasonable starting policy. BC game outcomes are logged separately in `bc_stats.csv` so a clean PPO chart can still be compared against the latest BC baseline.

5. **PPO fine-tuning** (`train_ppo.py` / `train_bc_ppo.py`): The BC-initialized policy improves through online RL. PPO updates use GAE advantages, clipped surrogate loss, a conservative entropy bonus, target-KL early stopping, and optional BC imitation anchor loss.

6. **Parallel scaling** (`rollout_worker.py` + `train_offline.py`): Multiple game instances collect rollouts independently, writing `.npz` files with checkpoint metadata. The offline trainer filters stale files, merges fresh batches, updates the model checkpoint, and workers periodically reload.

## Credits

- [sts_lightspeed](https://github.com/gamerpuppy/sts_lightspeed), the C++ simulator the current agent trains on, through the [sts_gym](https://github.com/Kiarash-m0hammadi/sts_gym) fork
- [Mod the Spire](https://github.com/kiooeht/ModTheSpire)
- [BaseMod](https://github.com/daviscook477/BaseMod)
- [Communication Mod](https://github.com/ForgottenArbiter/CommunicationMod)
- [Super Fast Mode](https://github.com/Skrelpoid/SuperFastMode)
- [SpireComm](https://github.com/ForgottenArbiter/spirecomm)
- Monster data sourced from [Spire Archive](https://www.spire-archive.com)
