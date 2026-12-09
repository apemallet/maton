# Jobs and artifacts

`configs/jobs/{job}.toml` defines an experiment. Each entry in `seeds` gets its
own run at `data/jobs/{job}-s{seed}/`. Omit `seeds` for one seed-0 run at
`data/jobs/{job}/`. Job names use alphanumeric, hyphen-separated segments and
may include directories such as `advanced/`. The `-sN` suffix is reserved for runs.

```text
job + walker + curriculum → train/
train/ + evaluation settings → eval/{evaluation}/ (all built by one process per job)
train/ snapshots → curve/curve.{json,png}   ([curve]: every-level success at each `every` transitions)
train/ metrics → plots/training.png   (return and curriculum level vs transitions)
biped-*-{report}-s{N} eval/ summaries + training metadata → data/reports/{report}/{report.md,comparison.png}
biped-*-{report}-s{N} progress/ → data/reports/{report}/levels.png   (curriculum level vs transitions, every seed)
saved episode → render/{evaluation}-seed{seed}.mp4   (episode i uses seed evaluation.seed + i)
saved episode → trace/{evaluation}-seed{seed}.json   (2D geometry for the talk's replay canvas)
recorded episodes of every job → data/web/   (the replay site; see web.md)
walker → data/walkers/{walker}/{zero,neutral}.png
eval, curriculum, or job TOML → data/{source}/levels/level-{level}-seed{seed}.png
talk/slides.html + referenced data/ media → data/talk/index.html   (`--config draft=1`: on-disk media only, placeholders for the rest)
```

`just report` builds the v4 comparison from evaluations already on disk.
Use `just report <name>` for other configured suites and `just report v4 -f` to refresh v4.

Evaluations step one walker at a time, so PPO, SAC and Dreamer evaluate on the CPU
(~85 s for seven evaluations vs ~8 min of per-step GPU launches); TD-MPC2's planner
keeps the GPU. `maton rollout` uses the same platform choice. Results agree per platform only: CPU and GPU physics diverge chaotically.

Each job selects exactly one algorithm and contains only its trainer table.
Walker and curriculum paths are relative to the job file (`../walkers/biped.toml`).
The job TOML defines the training seeds and evaluation protocols.

```toml
algorithm = "ppo"
seeds = [0, 1, 2]
render_seeds = [0]   # optional subset of training seeds for default videos
walker = "../walkers/biped.toml"
curriculum = "../curricula/walker.toml"
# [env], [training], [ppo] ...

[evaluations.level-1]
checkpoint = "final"  # or "step-00008192": actual saved transition count
level = 1            # optional; defaults to checkpoint's curriculum level
seed = 1000          # subsequent episodes increment this seed
episodes = 10
render = [0, 1, 2]   # zero-based indices; defaults to no videos

[evaluations.ood-nml-wide]   # zero-shot: held-out terrain and physics
level = 3                                    # required with curriculum
curriculum = "../curricula/no-mans-land-v2.toml"  # relative to the declaring TOML
env = { terrain_relative_height = true, gravity_scale = 0.8, randomize_gravity = 0.0 }
mpc = false          # TD-MPC2 only: the policy prior without MPPI planning

[curve]              # optional learning curve over every level
every = 262_144      # first snapshot at/after each multiple, plus the final weights
episodes = 10        # per level per snapshot; seed defaults to 2000
```

Evaluation defaults: final checkpoint, checkpoint level, seed 1000, one episode.
`curriculum`, `env` (any `[env]` setting) and `mpc` change only that evaluation; they
never retrain. Overrides must keep the observation and action sizes. The evaluation
signature includes the curriculum's contents.
`curve/` shows transfer and forgetting directly. Children with `inherit_evaluations = false`
drop the parent's curve too. Adding or changing a curve never retrains.
Each seed runs every named evaluation. The default videos are selected by
`render_seeds` and each evaluation's `render` indices. You can explicitly build
a video for any recorded episode.

# Fixed evaluation courses

Each course in [configs/evals](../configs/evals/) is a hand-authored layout
with the same geometry on every seed (16 m for the core suite; 24–30 m for the showcase courses).

| Course | Layout |
| --- | --- |
| `flat` | Level floor |
| `small-blocks` | Fourteen low blocks with varied spacing |
| `stairs` | Paired ascending and descending treads |
| `gaps` | Evenly spaced deep gaps, then variable gaps between 0.37–0.64 m platforms |
| `stair-gaps` | Paired treads and deep gaps, then variable gaps between 0.66–0.82 m two-tread platforms |
| `shallow-trenches` | 0.75 m and 4 m wide with 10–12 cm drops |
| `deep-trenches` | NML's 0.85 m crossing, then a 4 m crossing, both with deep drops |
| `duck` | Two long roofs separated by 2 m of open floor, with low blocks under the second |
| `gauntlet` | 30 m parkour course: hurdles, elevated tunnel, chasm islands, stairs, and low-clearance finale |
| `limbo-parkour` | 24 m progressive low roofs (1.00 m down to 0.87 m) over blocks, trench, and a deep gap |
| `sky-bridges` | 24 m stepped chasm islands (0.42–0.60 m gaps) with three overhead beams |

Reference a course as a held-out curriculum from a job in `configs/jobs/`.

```toml
[evaluations.duck]
curriculum = "../evals/duck.toml"
level = 1
seed = 1000
episodes = 20
env = { randomize_friction = 0.0, randomize_mass = 0.0, randomize_strength = 0.0, randomize_gravity = 0.0 }
```

For cross-job comparisons, match seeds, physics settings, and the simulated
episode time limit. Distance reached complements success on the widest gaps.

Set `length` in `[terrain]` to author fixed geometry. Floor spans are
`[left, right, height_or_depth]` in metres. `blocks` use positive heights,
`steps` use signed elevations, and `trenches` use positive depths. Unspecified
floor stays at zero elevation. `overhead` boxes use `[left, right, bottom, top]`
and can span floor obstacles. Leave 1 m clear at each end.

## NML v1 zero-shot

Jobs in [`configs/jobs/zero-shot/`](../configs/jobs/zero-shot/) evaluate completed
v4 seed-0 checkpoints from `progress/` without training. Each runs NML v1 level 1
(0.85 m pit) on seeds 1000–1009 with nominal physics and a 40.96 s limit.

```sh
uv run snakemake --cores 4 data/reports/nml-v1-zero-shot/report.md
```

The report uses the saved trajectories and links the selected replays.

The Dreamer NML v2 and v3 return figures use the first 3 million transitions.
Build either from its saved training log, for example with
`just build data/jobs/advanced/biped-dreamer-NML-v2-s0/plots/training-return-3000000.pdf`.

# Preview level geometry

```sh
just view-level evals/duck 1000
just view-level curricula/head-hitters 1000 6
just view-level jobs/head-hitters/ppo 1000 6
```

Pass the source relative to `configs/`, without `.toml`, then the episode seed
and an optional 1-based level (default 1). A job uses its resolved training
curriculum. The PNG shows the full course horizontally and uses the rollout
camera's height range with an extra 0.5 m above and below. Deep trenches can
extend below the frame. Use `just build` with the PNG path to generate it without
opening a viewer. No checkpoint is required.

# Inheritance and fine-tuning

A child job can inherit another job in `configs/jobs/` and train on a harder curriculum:

```toml
# configs/jobs/biped-ppo-harder.toml
extends = "biped-ppo-v4"
seeds = [0]
curriculum = "../curricula/harder.toml"  # create this curriculum first
continue_from = { job = "biped-ppo-v4-s0", checkpoint = "final" }

[training]
steps = 524_288          # additional transitions for this child
learning_rate = 0.00003
```

- `extends` names one job relative to `configs/jobs/`, without `.toml`. Tables merge recursively; values and arrays
  replace inherited values. Each job declares its own `seeds` and `render_seeds`.
  Evaluations and `continue_from` inherit too. References
  stay relative to the TOML that declares them. Set `inherit_evaluations = false`
  to replace inherited protocols (useful for a shorter curriculum). Cycles are rejected.
- Inheritance alone reuses settings. `continue_from.job` names a specific source
  run. Omit `checkpoint` for `final`, or select `step-XXXXXXXX` at a saved count.
  `final` is the completed source job's latest checkpoint, published under `train/`.
- A child can set its own `algorithm` and trainer table. It inherits the parent’s
  common settings and uses the new algorithm’s trainer settings.
- PPO, SAC, TD-MPC2, and Dreamer load model weights. Optimizers, replay, counters,
  environment state, and curriculum progress start fresh; the child starts at level 1,
  or at `[training] start_level` (e.g. the level its source reached; see `biped-*-v4-long-*`).
  Use the same algorithm and compatible model/observation/action shapes.
- Snakemake tracks ancestor TOMLs and resolved settings, and builds source `train/`
  before child `train/`. Inheritance alone does not build the parent. Source identity
  and checkpoint selection enter the child's training fingerprint.
- `just job biped-ppo-harder-s0 -n` previews the chain. `just job` builds it.
  Before `just train`, publish the parent with `just build data/jobs/<parent>/train`.
  Completed progress can be published without starting the trainer. Fetch shared checkpoints
  with `git lfs pull`. Paused children resume their own state.

# Build

```sh
just smoke                       # default: smoke-ppo, including one video
just job smoke-dreamer
just job biped-ppo-v4 -n             # preview all configured seeds
just job biped-ppo-v4-s0             # build one seed
just build data/jobs/biped-ppo-v4-s0/train
just build data/jobs/biped-ppo-v4-s0/eval   # all named evaluations, one process
just build data/jobs/biped-ppo-v4-s0/render/level-1-seed1000.mp4
just view-walker biped neutral
```

`uv run snakemake --config job=biped-ppo-v4` builds all configured seeds.
A concrete artifact path builds that artifact and its dependencies.

`just job head-hitters/ppo -n` previews the [head-hitters curriculum](curriculum.md#head-hitters).
Each learner (`ppo`, `sac`, `tdmpc2`, `dreamer`) trains from scratch on seeds 0,
1, and 2 with the same environment and budget. Each run evaluates 20 episodes
per level under nominal physics. Artifacts go under `data/jobs/head-hitters/{learner}-s{seed}/`.

The v2 forks use the lower clearance. `head-hitters-v2-symmetry` enables left-right
augmentation. `head-hitters-v2-dist` uses forward distance for the progress reward.

## Multi-GPU training

On your GPU allocation, run `just devices` to check what JAX can see. All four
learners default to the largest group of local GPUs that evenly divides their
global batch or PPO minibatch size. SAC and TD-MPC2 also shard environments and
replay, so the GPU count must divide `num_envs` too. PPO and Dreamer collect
rollouts on the first GPU. CPU runs use one device by default.

Set `multi_device = false` in the algorithm table to use one device, or `true`
to require all visible devices. The launch profile sets workflow resources.
Your scheduler or launcher sets which GPUs are visible.

# Sessions: pause, resume, share

Training happens in `data/jobs/{run}/progress/`, resumable on any machine.
`just train` and `just share` take a run name.

```sh
just train biped-tdmpc2-v4-s0 2   # train for 2 hours (blank: to completion); Ctrl-C pauses
just status                    # transitions, %, hours, sessions, level, return, machines
just share biped-tdmpc2-v4-s0     # commit progress, plus built eval/ and plots/ (binaries via Git LFS)
just job biped-tdmpc2-v4-s0       # resume to the full budget, then publish train/, evaluate, render
```

- Trainers save exact state in `progress/resume/` at every checkpoint interval and on pause.
  Same-machine resumes match uninterrupted training; PPO, SAC, and TD-MPC2 are bit-identical.
- `progress.json` logs each session: steps, hours, machine, device, git revision.
- Shared: progress log, metrics, run settings, resume state, latest model, evaluations, plots. Local only: videos
  (rebuild from `eval/`, or watch on the [replay site](web.md)), replay buffers, numbered snapshots, published `train/`. Off-policy resumes elsewhere refill replay
  with the current policy for `seed_steps` before updating; Dreamer always restarts replay.
- One machine trains a job at a time: `just share` and push when you stop; `git pull` before resuming.
- Changed training settings refuse to resume; use a new job name.
- Run `just install` once per clone to enable Git LFS. LFS stores every shared version:
  per share, biped PPO ≈ 1 MB, SAC ≈ 5 MB, TD-MPC2 (5M) ≈ 100 MB. Check your LFS quota.

# Rebuild policy

- `train/` publishes completed progress; it is `protected(directory(...))`. Configuration fingerprints
  reject changed training settings under an existing name, even without local
  Snakemake metadata. Create a new job name for a changed experiment.
- Job/walker/curriculum inputs are `ancient()` **only for timestamp purposes**;
  a semantic training fingerprint in rule parameters tracks their contents.
  Formatting, evaluation edits, and video selection do not retrain models.
- Source files are not workflow inputs. After relevant implementation changes,
  use `-f` on the artifact to rebuild, e.g.
  `just build data/jobs/biped-tdmpc2-v4-s0/render/level-7-seed1000.mp4 -f`.
  With current dependencies, this rerenders saved trajectories without evaluation.
  Missing or stale data dependencies still rebuild; inspect with `-n` first.
- Lockfile changes remain normal dependencies. Training reruns fail on protected
  outputs. Use a new job name, or deliberately remove the old protected training
  directory before rebuilding. Training resumes from `progress/`, never `train/`.
- After rule input definitions change, clear outdated dependency metadata with
  `uv run snakemake --cleanup-metadata PATH ...` for affected outputs. This keeps
  artifacts intact; training identity checks still apply.
- Evaluation and video outputs rebuild normally. Each directory belongs to one
  rule; evaluation and rendering live outside the protected training directory.
- Builders stage results beside their destination and publish after success.
  Failed training/evaluation leaves no partial final directory.
- Training retains resolved `run.json`, metrics, checkpoints, and `provenance.json`
  with training settings/fingerprint, Git revision/dirty status, source digest,
  and lockfile digest. Keep `.snakemake/` locally for dependency metadata.

Existing `data/` runs are historical artifacts and are not moved or adopted.

# Execution

`profiles/default/config.yaml` defaults to one local core and one training slot.
Rules declare threads, memory (MB), runtime (minutes), and training slots. Override
resources with `--set-resources train:mem_mb=16384 train:runtime=1440` and threads
with `--set-threads train=4`; `--cores` controls total local concurrency.

For remote execution, install the appropriate Snakemake executor plugin and pass
an executor profile with `--profile PATH`. Put scheduler/GPU allocation there;
set `dreamer.platform` in the job for the model's compute platform. No remote
provider is assumed or configured by this repository.

# Advanced training

The long TD-MPC2 child lives in `configs/jobs/advanced/`; its [course and efficiency gate](curriculum.md#no-mans-land)
are separate from the baseline curriculum. The profile supplies 16 GB memory and
72 h runtime allowances; use a GPU host or add an executor profile for your scheduler.

```sh
just job advanced/biped-tdmpc2-NML-s0 --profile profiles/advanced -n
just job advanced/biped-tdmpc2-NML-s0 --profile profiles/advanced
# After the parent train/ exists, bounded sessions also work:
just train advanced/biped-tdmpc2-NML-s0 2
```

The DAG includes `biped-tdmpc2-v4-s0/train` → child `train` → 100 held-out evaluations on level 2,
three videos, and training plots. Status discovers nested jobs; share uses their full names.

# No Man’s Land v2

The [TD-MPC2](../configs/jobs/advanced/biped-tdmpc2-NML-v2.toml) and
[DreamerV3](../configs/jobs/advanced/biped-dreamer-NML-v2.toml) forks each train
for 16.8 million transitions from their matching v4 walking checkpoint. They use
the [five-level gap curriculum](curriculum.md#no-mans-land). Each saves a snapshot
every 1.05 million transitions. After training, Snakemake evaluates the first snapshot
on its active level and snapshots 4, 8, and 12 on the hard course. Final
evaluations use 100 shared seeds each on hard and hard with the efficiency penalty.

On the Linux CUDA host, with `CUDA_VISIBLE_DEVICES` already set:

```sh
just devices
just job advanced/biped-tdmpc2-NML-v2-s0 --workflow-profile profiles/multi-gpu
just job advanced/biped-dreamer-NML-v2-s0 --workflow-profile profiles/multi-gpu
```

- Run one workflow at a time per visible device set. The profile serializes
  training and GPU evaluations within a workflow and declares 65,536 MB of host
  memory and a seven-day training runtime. The calling environment owns GPU allocation.
- These presets explicitly require all visible devices. Make `batch_size` and
  TD-MPC2's `num_envs` divisible by your GPU count. Align the training budget and
  checkpoint interval to `num_envs`, and update the evaluation checkpoint names
  if the saved steps change.
