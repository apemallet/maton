# Walker structure

Each job sets `walker = "path/to/walker.toml"`, relative to that job.
Examples live in [configs/walkers](../configs/walkers):

- `basic.toml`: original four-motor biped with spherical feet.
- `biped.toml`: capsule feet and straight neutral position targets; used by the walking job.
- `quadruped.toml`: four legs, eight motors; select it by changing the job's `walker` path.
- `human.toml` models a pelvis, articulated torso and neck, and paired arms and legs.
  The head is fixed to the neck. The walker has 15 pitch motors, rigid hands
  and feet, and a contact sensor on each foot.
  Position targets approximate typical adult sagittal motion. Each physical
  limit is 15% farther from neutral. References include [CDC limb measurements](https://archive.cdc.gov/www_cdc_gov/ncbddd/jointrom/index_1704899060.html),
  [shoulder flexion](https://doi.org/10.1186/s12891-020-03665-9) and [extension](https://ora.ox.ac.uk/objects/uuid%3Aa937bb8e-26e3-44e4-b5d5-e245d58414ca/files/scz30ps99t#page=153),
  [wrist motion](https://doi.org/10.2340/1650197719861857), and
  [neck](https://doi.org/10.4274/jtss.galenos.2023.33042) and [back motion](https://doi.org/10.4184/jkss.1997.4.2.187).

Preview a structure without training or a display server:

```sh
just view-walker                              # default biped
just view-walker quadruped
just view-walker human
just view-walker basic neutral
```

Snakemake saves `data/walkers/<name>/<pose>.png` with side/front/top views, numbered joints, and a
joint-name key. Default pose `zero` has zero joint angles; `neutral` uses motor neutral
targets, leaving passive joints at zero. CLI: `uv run maton view-walker FILE [--neutral] [--output PNG]`.

Structures are assembled into MuJoCo bodies, joints, motors, and touch sensors.
Run snapshots embed the resolved physics and control settings.
Changing structure requires a new policy with matching input/output sizes.

## Replay face

The biped has a profile face on its torso, and the human walker has one on its
head. Set `[face]` with `body`, body-local `pos` in metres, and `size` in metres.
An evaluation can override the anchor with `[evaluations.<name>.face]`.

- Mouth curves with signed reward rate, smoothed over 400 ms and then z-scored
  within the rollout. The corners lift above the lower of the mean and the
  40th percentile.
- Eye rests slightly open with a low, flat brow. Both react above 0.70 standard
  deviations above the rollout mean and reach full expression at 2.8.

Surprise is smoothed before z-scoring within each episode, with a 35 ms attack
and a 640 ms release. It uses absolute critic TD error, or deviations from
recent rewards in older recordings.
The critic target bootstraps at time limits and uses zero future value at terminal
states. For SAC the residual uses the evaluation action and environment reward.
The overlay appears in MP4 and canvas replays, and the side preview shows the
resting face. Raw diagnostics are saved in `trajectory.npz`.

The four `configs/jobs/zero-shot/biped-*-face.toml` examples use the existing
v4 biped checkpoints on Small Blocks (seed 1002) and Gauntlet (seed 1000).

```sh
uv run snakemake --cores 2 data/jobs/zero-shot/biped-{ppo,sac,tdmpc2,dreamer}-face-s0/{render/{gauntlet-seed1000,small-blocks-seed1002}.mp4,trace/{gauntlet-seed1000,small-blocks-seed1002}.json}
```

## Walker TOML example

```toml
name = "hopper"
spawn_height = 0.8

[[bodies]]
name = "torso"                 # exactly one body without a parent
[[bodies.geoms]]
type = "box"
size = [0.12, 0.1, 0.15]       # box half-extents
mass = 2.0

[[bodies]]
name = "leg"
parent = "torso"
pos = [0, 0, -0.15]           # parent-relative attachment point
[bodies.joint]                # omit for a fixed link
name = "hip"
range = [-1.2, 1.2]           # radians; must contain initial angle zero
[bodies.joint.motor]          # omit for a passive hinge
# Actions are normalized to [-1, 1] in both control modes.
torque_limit = 20.0
kp = 30.0
kd = 2.0
target_range = [-1.0, 1.0]     # inside physical range
neutral = 0.0                 # defaults to target midpoint
[[bodies.geoms]]
type = "capsule"
fromto = [0, 0, 0, 0, 0, -0.5]
size = [0.05]                 # radius
mass = 0.8
contact = true                # adds one touch sensor
```

- Units: metres, kilograms, radians. Names use letters, digits, underscores;
  `root_` is reserved. Unknown fields are rejected.
- Root: x/z slides and pitch hinge, placed at `spawn_height`; root `pos` is zero.
  Height-based posture and success thresholds scale with `spawn_height`.
- Layout: unique body names and a connected, acyclic parent tree. Declaration order
  need not put parents first. Each body has at least one mass-bearing geom.
- Joints: one optional y-axis hinge per body; `damping=0.5`, `armature=0.02`.
  Fixed links add no coordinates. Passive hinges are observed but receive no action.
- Geometry: `sphere` (one radius), `capsule` (radius plus `fromto` endpoints),
  `box` (three half-extents). `pos=[0,0,0]`, `rgba=[0.2,0.35,0.8,1]`,
  `contact=false` by default. Capsule endpoints define its placement.
- Motors: at least one required. Gains and torque limits are per joint.
  `[env].control_mode` chooses torque or position control for the whole walker.
- Ordering: depth-first body traversal, preserving sibling declaration order.
  Actions follow motor joints; contact observations follow marked geoms.
  Input/output sizes derive from the assembled model, including passive joints.
- Physics remains planar. Walker geoms collide with terrain, without self-collision.
