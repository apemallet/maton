# Curriculum

Jobs set `curriculum = "curricula/walker.toml"`, relative to the job file.
The separate [curriculum TOML](../configs/curricula/walker.toml) defines:

| Level | Course |
| --- | --- |
| 1 | Flat floor: learn to walk to the end |
| 2 | Small blocks (5–10 cm) in half the slots |
| 3 | **Step-ups:** plateaus and lasting drops (±0.3 m), no obstacles |
| 4 | Larger blocks (7–14 cm) in half the slots |
| 5 | Blocks, steps, and shallow trenches 0.4–1 m wide (adjacent ones merge) |
| 6 | Deep (5–10 m) gaps, 0.35–0.5 m wide, on stepped floor |
| 7 | Dense mixed terrain, ±0.45 m steps, treacherous 10–20 m gaps |

Every gap is wider than the biped foot (~0.31 m), so holes cannot be bridged
by a single footfall. Obstacles are placed randomly within their slots.

Courses are 8 m: 1 m clear start, six 1 m obstacle slots, then 1 m clear
**run-out** before the finish line, so a lunge over the last obstacle cannot win.
Floor continues 2 m past the finish. Promotion needs **15 successes among the last
20 episodes** at a level (`successes_required`, `window`; global or per level): v3's
7-of-10, checked after every episode, let a ~30% policy through on a lucky streak.
**Replay:** `replay = 0.25` makes a quarter of training episodes play a uniformly
chosen earlier level; they never count toward promotion. Evaluations never replay. Success means crossing the finish line
upright. Finishing the last level marks the curriculum complete; training
continues there until its transition budget is exhausted.

PPO shares one progression counter across environments. Promotion affects new
episodes only. Already-running episodes retain their level, and their later
finishes cannot count toward a different level. Dreamer changes level on reset.
Trainers retain the policy and optimizer across promotions. Dreamer, TD-MPC2, and
SAC restart all environments and clear replay when the efficiency penalty changes
(continual Dreamer keeps it; see [below](#reset-free-continual-training)).

Episodes end (terminate) when the walker:
- crosses the finish line: a success only if upright;
- stays fallen for `env.fall_timeout` (1 s), or sinks `env.sink_depth` (0.5 m) below
  the local base floor (steps included), e.g. into a deep gap: failures. Brief stumbles and shallow recesses recover;
- leaves the course backwards, or the simulation becomes invalid.

Otherwise the time limit truncates. Hopeless states no longer idle until timeout.

Shared `[terrain]` defaults are overlaid by `[levels.terrain]`. Keep `slots`,
`spacing`, `start_length`, and `run_out` identical across levels (fixed MJX shapes).
Obstacle height/depth vary from 50–100% of configured maxima; widths and step
sizes are sampled from `[min, max]` ranges; gap/block/step frequencies are probabilities, so not every sampled course has a gap.

Run snapshots embed the entire resolved curriculum. Checkpoints and summaries
include the current level and success count; metrics record progression.
Saved level indices are zero-based; the CLI uses level numbers starting at one.
`maton rollout RUN --output EVAL --level 7` explicitly tests the final level.
A job's `[curve]` evaluates snapshots on every level: see [workflow](workflow.md).
Omit `--level` to evaluate the checkpoint's current level. Episode metadata
records the level and successful completion.

# Head hitters

[Head hitters](../configs/curricula/head-hitters.toml) adds level 6 after shallow
trenches. Suspended blocks span the lane with 1.04–1.12 m of clearance above the
local floor and remain in the dangerous-gaps and treacherous-terrain levels.
The walker can see them with its existing lidar and duck underneath.

[Head hitters v2](../configs/curricula/head-hitters-v2.toml) lowers the clearance
to 0.94–1.02 m. Preview the forked jobs with `just job head-hitters-v2/ppo -n`.
[Head hitters showcase](../configs/curricula/head-hitters-showcase.toml) scales the
procedural course to 24 m (`long-limbo`, `long-treacherous`, `extreme-chaos`) for
extended-horizon evaluation on `head-hitters-v2/dreamer-extended`.

- `head_hitter_frequency` is the per-slot probability of a suspended block, sharing
  slots with floor blocks and gaps. `block_width` controls both kinds of block.
  `head_hitter_clearance` and `head_hitter_thickness` set the vertical bounds.
- The curriculum's `pain_penalty = 0.5` applies once per action with a block
  contact during any physics substep. Foot soles can bear weight on blocks freely.
- All levels use `efficiency_penalty = 2.0` as a shared default. The jobs add
  `fall_penalty = 5.0` per second fallen and up to `upright_reward = 0.5` per second.

# No Man’s Land

[NML v2](../configs/curricula/no-mans-land-v2.toml) keeps the 8.25 m course and
0.8 m pit depth. Each level promotes after 15 successes in the last 20 episodes
(75%, as the walking curriculum). Level replay stays off: it would mix unpenalized
and penalized rewards in one replay buffer.

| Level | Central gap | Efficiency penalty |
| --- | --- | --- |
| 1 | 0.25 m | 0 |
| 2 | 0.45 m | 0 |
| 3 | 0.65 m | 0 |
| 4 | 0.85 m | 0 |
| 5 | 0.85 m | 2 |

Levels 4 and 5 use identical terrain. See [workflow runs](workflow.md#no-mans-land-v2)
for the DreamerV3 and TD-MPC2 jobs.

## Original course

[`no-mans-land.toml`](../configs/curricula/no-mans-land.toml) has **two levels sharing identical terrain**:
8.25 m with hard-level random blocks and exactly one central pit, **0.85 m wide ×
0.8 m deep**. Other slots never contain gaps. Central pit dimensions stay fixed;
blocks retain the usual size randomization. The pit is wider than the previous
maximum gap (0.65 m), but shallower than the biped (~1.16 m tall). Jumping across
or climbing out are intended strategies; feasibility still needs training evidence.

The [advanced TD-MPC2 job](../configs/jobs/advanced/biped-tdmpc2-NML.toml)
loads the v4 policy, then trains for **16,777,216 additional transitions**.
Episodes allow 40.96 s; falls allow 3 s to recover. Height checks use local terrain
(`env.terrain_relative_height`) so standing on the pit floor does not count as fallen.
The progress potential keeps the base floor, so pit and block edges cause no reward jumps.
Observations and policy shapes stay compatible with the parent checkpoint.

# Efficiency as a second level

```toml
[[levels]]
name = "no-mans-land"
successes_required = 4
window = 10
efficiency_penalty = 0.0

[[levels]]
name = "no-mans-land-efficient"
efficiency_penalty = 2.0
```

- **Level 1:** learn to cross, with no efficiency penalty. Four successes among the
  last ten episodes promote to level 2.
- **Level 2:** identical course, with the penalty active immediately. Passing this
  level marks completion; training continues with the penalty to the full budget.
- `efficiency_penalty` belongs to each level and defaults to zero. Every episode uses
  its own level's penalty; pause/resume preserves the current level. Curricula may
  start directly on hard terrain for fine-tuning.
- Work is `Σ |joint torque × joint velocity| × physics dt`, integrated at every
  physics substep, including braking. Reward subtracts `efficiency_penalty × work / (mass × gravity)`,
  using the episode's randomized mass and gravity.
  No Man’s Land uses weight **2**; its earlier action-cost and survival bonuses are zero.
- Dreamer/TD-MPC2/SAC clear and refill replay with the learned policy when the penalty starts,
  restarting all environments on the new level, so old unpenalized episodes cannot
  refill the new buffer.
- Evaluations report success, work (J), and **cost of transport**: total work divided
  by the episode's `mass × gravity × distance`. Successful crossings alone enter mean transport cost
  and crossing time; failed episodes never appear as efficient successes.
  Evaluation returns use the selected level’s reward; the advanced job evaluates level 2.

Mechanical work measures motion efficiency; it is not an electrical battery model.

# Reset-free continual training

One walker, one lifetime, no resets (`env.continual`).
[curricula/continual.toml](../configs/curricula/continual.toml) cycles five regimes, 160k
transitions each (`regime_steps = 20_000` × 8 environments):

| Regime | Change |
| --- | --- |
| `flat` | Nominal |
| `blocks-and-steps` | 7–14 cm blocks, ±0.3 m steps |
| `low-friction` | Half friction, small blocks |
| `head-hitters-and-trenches` | Roofs at 1.04–1.12 m, shallow trenches |
| `heavy-weak` | 1.25× mass, 0.75× motor strength, blocks and steps |

- **Endless terrain:** a window of slots with a backstop wall behind. Each slot walked, one is
  dropped, one is sampled ahead, and `x` shifts back. The policy cannot tell.
- **Regime switches:** new slots use the new regime (old ones stay until passed); physics ramps
  over `env.physics_ramp_steps`.
- **Reward:** `progress_scale × Δx − control − effort − pain − fall penalty`. No finish bonus
  or posture potential, so there is nothing to farm by falling and recovering.
- **No rescue:** falling is not terminal; the walker must get up. A numerical blow-up restores
  the previous pose at rest, with reward −1.
- **Replay is never cleared.** `metrics.jsonl` has one row per 2048 transitions (and per regime
  switch): `window_return`, `mean_speed`, `fallen_fraction`, `regime`.
- **Pause/resume** keeps the regime schedule; terrain, pose, and replay start fresh.
- **Evaluation** is episodic (`continual = false`) on [configs/evals/](../configs/evals/).

```sh
just job continual/smoke-dreamer   # CPU end-to-end check, under a minute
just job continual/biped-dreamer   # the real run: 1.6M transitions, needs a CUDA GPU
```
