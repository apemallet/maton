# Historical experiments

Paths below refer to pre-workflow runs and their original configuration names.
New runs use [named jobs](workflow.md).

# Initial CPU checks

Original `configs/walker.toml`, seed 0, before shared `[training]` settings:

| Agent | Budget | Updates | Result |
| --- | --- | --- | --- |
| PPO | 256 transitions | 4 | Finite loss/gradients; five completed training episodes |
| DreamerV3 | 128 decisions | 8 | Finite metrics/parameters; two completed training episodes |

Artifacts: `data/ppo-dev`, `data/dreamer-dev`. Fresh checkpoint evaluations at
course seed 1000 are saved under `data/ppo-eval` and `data/dreamer-eval`.
PPO displaced −0.72 m before falling; Dreamer displaced +0.15 m before falling.
These short runs validate integration and stability, not learned walking.

Also checked one-slot smoke runs, batched PPO time-limit resets, seeded Dreamer
checkpoint reload, exact saved course geometry, and headless MP4 rendering.
Increase training budgets only after reviewing losses, returns, and videos.

# Level-1 tuning (walker.toml, CPU)

Success = deterministic policy finishes the 4 m flat course upright; 10 held-out
seeds (`rollout --level 1`). Shared env: position control, `progress_scale=20`,
`upright_reward=0.1`, `finish_reward=25`.

| Trainer | Change | Seeds | Level-1 finishes |
| --- | --- | --- | --- |
| PPO | original (`upright_reward=1`, `initial_std=0.03`) | 0 | 0/5 — stood still (return ≈ standing ceiling) |
| PPO | `initial_std=0.2`, `entropy=0`, `upright_reward=0.1`, `episode_length=512` | 0, 1, 2 | 9/10, 6/10, 10/10 |
| PPO | same, `initial_std=0.4` | 1, 2 | 0/10, 0/10 (relies on noise) |
| PPO | same, `episode_length` 640 / 800 | 0–2 / 1–2 | 0/10 on 5 of 6 runs; collapses prone |
| Dreamer | upstream std (0.1–1.0), lr 3e-4 | 0 | 0/10 — flails, ≈3% upright |
| Dreamer | `policy_maxstd=0.3`, `learning_rate=1e-4`, `episode_length=800` | 0 (×2) | 7/10, 9/10 |
| Dreamer | same, `learning_rate=4e-5` | 0 | 0/10 at 262k |
| Dreamer | same as 1e-4 row, `episode_length=512` | 0 | 0/10 — upright but ~0.09 m/s, too slow |
| Dreamer | `deter=64`, `stoch=classes=16`, 512 | 0 | 0/10 — falls backward |

Friction / motors (512 steps, Dreamer seed 0, 393k):

| Change | Level-1 finishes |
| --- | --- |
| `friction=1.6` | 10/10 |
| `torque_limit=40, kp=60, kd=4` | 4/10 |
| both | 0/10 |

Seed check of `friction=1.6` from `walker.toml` (524k steps):

| Trainer | Seeds 0 / 1 / 2 |
| --- | --- |
| PPO | 10/10, 0/10, 0/10 |
| Dreamer | 10/10 (scratch run), 0/10, 0/10 |

`friction=2.5` / `4.0` (seed 1): 0/10 for PPO and Dreamer. Results so far are
seed-0 specific; judge changes on at least three seeds.

Fourier observation (`angle_harmonics=2`; no height, course position, or previous
action), `walker.toml` as committed (512 steps, `friction=1.6`), 524k steps:

| Trainer | Seeds 0 / 1 / 2 |
| --- | --- |
| PPO | 0/10, 0/10, 0/10 (falls; 8–22% upright) |
| Dreamer | 10/10 (finishes in ~154 steps), 0/10, 0/10 (upright but slow, 1.4 / 2.8 m) |

Open issue: PPO needs `episode_length=512`; Dreamer needs ≈800. Falls never
terminate, so fallen walkers waste most of a long episode. `configs/walker.toml`
currently uses 512 (PPO passes; Dreamer does not).

# v3 course

Biped seed 0, 524k transitions (`*-v3-s0`, now `*-v4-s0` with the changes below).
Holes wider than the foot, steps and drops, jittered obstacles, physics randomization,
7-of-10 promotion. Dreamer at upstream size12m, PPO at 256 units. Successes / 10:

| Trainer | Hours | L1 flat | L2 small blocks | L3 larger blocks | L4 step-ups | L5 shallow trenches | L6 | L7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dreamer | 0.82 | 10 | 10 | 8 | 10 | 1 | 0 | 0 |
| TD-MPC2 | 1.23 | 9 | 7 | 4 | 9 | 1 | 0 | 0 |
| SAC | 0.43 | 10 | 8 | 1 | 9 | 2 | 0 | 0 |
| PPO | 0.18 | 8 | 0 | 0 | 0 | 0 | 0 | 0 |

- Larger blocks were the wall: SAC and TD-MPC2 spent 250–320k transitions there.
  Step-ups then passed within ~5k transitions. Nobody trained on deep gaps except
  Dreamer (reached L6 at 409k), so v2's TD-MPC2 gap crossings did not recur: v2 gaps
  were often narrower than the foot, and v2 TD-MPC2 reached gaps at 71k.
- Little forgetting: Dreamer stayed 10/10 on L1, L2, L4. SAC's L3 promotion was a lucky
  7-of-10 streak (25% success on 20 seeds at promotion, 35% at the end).
- v4: steps before larger blocks, 15-of-20 promotion, 25% level replay; see below.

# v4

`biped-{ppo,sac,dreamer,tdmpc2}-v4-s{0,1,2}`: three seeds per learner, 786,432
transitions each (12 snapshots at 65,536), identical `[env]` with physics randomization
(friction ±25%, mass ±15%, strength ±15%, gravity ±5%). Dreamer uses replay ratio 32
(`train_every = 32`, upstream default) and full size12m depth (`layers = 3, blocks = 8`).
No `[curve]`: GPU time goes to seeds, not intermediate checkpoints.

All evaluations: final weights, seeds 1000–1019 (20 episodes), **nominal physics**
(randomization off), so terrain and physics effects stay separate.

| Suite | Evaluations | Held out |
| --- | --- | --- |
| In-distribution | `level-1` … `level-7` (walker.toml) | — |
| OOD physics, level 2 | `ood-low-friction` (0.8), `ood-low-gravity` (×0.8), `ood-high-gravity` (×1.2), `ood-heavy-weak` (mass ×1.25, strength ×0.75) | Outside the training box |
| OOD terrain | `ood-nml-medium` (0.45 m pit, NML-v2 level 2), `ood-nml-wide` (0.65 m, level 3) | Never-seen pits; `terrain_relative_height` |

TD-MPC2 also runs every suite with `mpc = false` (`nompc-*`): same checkpoint, policy
prior only. Only `s0` renders videos. `just report` tabulates and plots whichever seeds
have finished (`data/reports/v4/report.md`, `comparison.png`): suite means, then every
evaluation, with each OOD physics shift's per-seed change (Δ pp) from nominal `level-2`.

Results (TD-MPC2: s0, s1; others s0–s2). Success % over seeds, 20 courses each:

| Learner | L1 | L2 | L3 | L4 | L5 | L6 | L7 | μ ½ | g ×0.8 | g ×1.2 | heavy-weak | pit 0.45 | pit 0.65 | Reached |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dreamer | 100 | 97 | 93 | 83 | 43 | 7 | 0 | 80 | 92 | 95 | 83 | 2 | 0 | L6 ×3 |
| TD-MPC2 | 100 | 85 | 92 | 65 | 25 | 12 | 0 | 65 | 88 | 100 | 52 | 10 | 5 | L4, L6 |
| TD-MPC2 no MPC | 88 | 65 | 75 | 50 | 28 | 2 | 0 | 40 | 62 | 58 | 35 | 5 | 5 | — |
| SAC | 100 | 92 | 78 | 57 | 23 | 7 | 0 | 55 | 88 | 87 | 62 | 3 | 0 | L5, L4, L5 |
| PPO | 100 | 3 | 2 | 0 | 0 | 0 | 0 | 5 | 3 | 0 | 3 | 2 | 0 | L2 ×3 |

- No run reached level 7; its zeros are zero-shot. Dreamer degrades least under physics
  shifts; only TD-MPC2 s1 crosses pits more than once, with or without MPPI.
- Failure styles: Dreamer s2 freezes at gaps (12/20 L6 timeouts), TD-MPC2 falls in,
  SAC times out upright, PPO falls on the first block.
- `biped-tdmpc2-v4-jacobian-s0` (tanh-Jacobian entropy): 4.7 s on L1 vs 8.5 s, but 0/20 on L2 vs 16/20.

# v2 course

Biped seed 0, 524k transitions, the 8 m v2 course (`*-v2-s0`). Successes over 10
held-out episodes per level; one video per level under `render/`.

| Trainer | Hardware | Hours | L1 | L2 | L3 | L4 | L5 | L6 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TD-MPC2 | RTX 3080 | 1.39 | 10 | 9 | 4 | 9 | 7 | 6 |
| Dreamer | CPU | 1.18 | 10 | 10 | 9 | 8 | 0 | 0 |
| SAC | RTX 3080 | 0.30 | 10 | 10 | 1 | 3 | 3 | 0 |
| PPO | RTX 3080 | 0.18 | 0 | 0 | 0 | 0 | 0 | 0 |

- TD-MPC2 alone crosses gaps; Dreamer is the most reliable on blocks.
- SAC stays upright (93–100%) but stalls in front of obstacles (~4.5 m).
- PPO walks upright at ~0.31 m/s and times out at ~6.5 m: `episode_length = 512`
  (20.5 s) was kept when the course doubled, requiring ≥ 0.39 m/s. Not a fair PPO result;
  rerun with a longer `episode_length` under a new job name.
- `basic-*-v2-s0` (8k transitions) are integration checks: 0/10 everywhere, as expected.

# v1 course baseline (superseded)

Biped seed 0, 524k transitions, the original 4 m course: 3 obstacle slots, no
run-out, falls never ended episodes, promotion after 5 cumulative successes.
Configs and local artifacts are retired; code and artifacts remain in Git history
at `db0f66aa`.
SAC and PPO were not run. Successes over 10 held-out episodes per level:

| Trainer | Hours | L1 | L2 | L3 | L4 | L5 | L6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TD-MPC2 (RTX 3080) | 1.41 | 10 | 10 | 6 | 4 | 5 | 2 |
| Dreamer (CPU) | 1.05 | 10 | 10 | 7 | 7 | 0 | 0 |

Flaws found in the videos, fixed in v2 (`*-v2-s0` jobs): a walker crossing the finish
line fallen fell off the end of the world; the last obstacle sat ~0.3 m before the
finish, so a lunge could win; fallen walkers idled until timeout; a few lucky
finishes promoted (Dreamer reached level 6 by 160k, then stalled near zero return).
