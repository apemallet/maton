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

## Results

Three seeds each. Success % (mean over seeds, 20 courses each). Hours: wall-clock
training on the RTX 3080, mean over seeds.

| Learner | Hours | L1 | L2 | L3 | L4 | L5 | L6 | L7 | μ ½ | g ×0.8 | g ×1.2 | heavy-weak | pit 0.45 | pit 0.65 | Reached |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dreamer | 0.82 | 100 | 97 | 93 | 83 | 43 | 7 | 0 | 80 | 92 | 95 | 83 | 2 | 0 | L6 ×3 |
| TD-MPC2 | 1.83 | 100 | 85 | 95 | 62 | 30 | 13 | 0 | 63 | 88 | 98 | 60 | 10 | 3 | L4, L6, L5 |
| TD-MPC2 no MPC | same | 92 | 58 | 82 | 57 | 35 | 3 | 0 | 35 | 67 | 55 | 42 | 7 | 3 | — |
| SAC | 0.42 | 100 | 92 | 78 | 57 | 23 | 7 | 0 | 55 | 88 | 87 | 62 | 3 | 0 | L5, L4, L5 |
| PPO | 0.28 | 100 | 3 | 2 | 0 | 0 | 0 | 0 | 5 | 3 | 0 | 3 | 2 | 0 | L2 ×3 |

Suite means (seed range): ID L1–7 Dreamer 60% (51–66), TD-MPC2 55% (46–63), no MPC
47% (31–57), SAC 51% (45–56), PPO 15% (14–16); OOD physics 88 / 77 / 50 / 73 / 3%;
NML pits 1 / 7 / 5 / 2 / 1%. Full tables: `just report` → `data/reports/v4/`.

**Generalization from nominal L2** (mean Δ pp; each shift is the L2 course with held-out physics):

| Learner | μ ½ | g ×0.8 | g ×1.2 | heavy-weak |
| --- | --- | --- | --- | --- |
| Dreamer | −17 | −5 | −2 | −13 |
| TD-MPC2 | −22 | +3 | +13 | −25 |
| TD-MPC2 no MPC | −23 | +8 | −3 | −17 |
| SAC | −37 | −3 | −5 | −30 |

Per seed, successes / 20 as s0 / s1 / s2 (OOD physics: Δ pp from that seed's L2):

| Eval | Dreamer | TD-MPC2 | TD-MPC2 no MPC | SAC | PPO |
| --- | --- | --- | --- | --- | --- |
| `level-1` | 20 / 20 / 20 | 20 / 20 / 20 | 15 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 |
| `level-2` | 20 / 20 / 18 | 16 / 18 / 17 | 9 / 17 / 9 | 18 / 19 / 18 | 1 / 1 / 0 |
| `level-3` | 20 / 20 / 16 | 17 / 20 / 20 | 13 / 17 / 19 | 19 / 12 / 16 | 0 / 1 / 0 |
| `level-4` | 17 / 20 / 13 | 9 / 17 / 11 | 5 / 15 / 14 | 14 / 6 / 14 | 0 / 0 / 0 |
| `level-5` | 13 / 9 / 4 | 1 / 9 / 8 | 0 / 11 / 10 | 6 / 5 / 3 | 0 / 0 / 0 |
| `level-6` | 2 / 1 / 1 | 1 / 4 / 3 | 1 / 0 / 1 | 1 / 1 / 2 | 0 / 0 / 0 |
| `level-7` | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| `ood-low-friction` | 19 / 19 / 10 (−5 / −5 / −40) | 15 / 11 / 12 (−5 / −35 / −25) | 9 / 7 / 5 (+0 / −50 / −20) | 12 / 9 / 12 (−30 / −50 / −30) | 0 / 2 / 1 |
| `ood-low-gravity` | 20 / 20 / 15 (+0 / +0 / −15) | 16 / 19 / 18 (+0 / +5 / +5) | 8 / 17 / 15 (−5 / +0 / +30) | 20 / 17 / 16 (+10 / −10 / −10) | 1 / 0 / 1 |
| `ood-high-gravity` | 20 / 20 / 17 (+0 / +0 / −5) | 20 / 20 / 19 (+20 / +10 / +10) | 8 / 15 / 10 (−5 / −10 / +5) | 18 / 19 / 15 (+0 / +0 / −15) | 0 / 0 / 0 |
| `ood-heavy-weak` | 20 / 20 / 10 (+0 / +0 / −40) | 5 / 16 / 15 (−55 / −10 / −10) | 3 / 11 / 11 (−30 / −30 / +10) | 17 / 11 / 9 (−5 / −40 / −45) | 1 / 1 / 0 |
| `ood-nml-medium` | 1 / 0 / 0 | 0 / 4 / 2 | 0 / 2 / 2 | 0 / 1 / 1 | 0 / 1 / 0 |
| `ood-nml-wide` | 0 / 0 / 0 | 0 / 2 / 0 | 1 / 1 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

**Promotions**: first transition (k) at each level, s0 / s1 / s2 (— = never reached):

| Learner | L2 | L3 (steps) | L4 (larger blocks) | L5 | L6 |
| --- | --- | --- | --- | --- | --- |
| Dreamer | 113 / 104 / 103 | 160 / 198 / 154 | 198 / 247 / 213 | 292 / 273 / 383 | 688 / 704 / 531 |
| TD-MPC2 | 71 / 16 / 22 | 569 / 155 / 221 | 675 / 167 / 258 | — / 436 / 481 | — / 675 / — |
| SAC | 30 / 30 / 22 | 296 / 215 / 79 | 311 / 223 / 143 | 655 / — / 438 | — |
| PPO | 243 / 204 / 221 | — | — | — | — |

**vs v3** (seed 0 there, 10 courses; v4 means over three seeds, nominal physics). Success %,
by course (v3 put larger blocks at L3 and step-ups at L4):

| Learner | Flat | Small blocks | Step-ups | Larger blocks | L5 | L6 |
| --- | --- | --- | --- | --- | --- | --- |
| Dreamer | 100 → 100 | 100 → 97 | 100 → 93 | 80 → 83 | 10 → 43 | 0 → 7 |
| TD-MPC2 | 90 → 100 | 70 → 85 | 90 → 95 | 40 → 62 | 10 → 30 | 0 → 13 |
| SAC | 100 → 100 | 80 → 92 | 90 → 78 | 10 → 57 | 20 → 23 | 0 → 7 |
| PPO | 80 → 100 | 0 → 3 | 0 → 2 | 0 → 0 | 0 | 0 |

- No run reached level 7; its zeros are zero-shot. Dreamer degrades least under physics
  shifts. Low friction and heavy-weak are the hard shifts; SAC loses most (−37, −30 pp).
  Higher gravity *helps* TD-MPC2 (+13 pp).
- TD-MPC2 is best on deep gaps (L6 13%), crosses the medium pit most (10%), and is the only
  learner to cross the wide pit, with or without MPPI. MPPI adds most under physics shifts
  (77% vs 50%; ID 55% vs 47%).
- Step-ups (L3) passed in 8–64k transitions (TD-MPC2 s0: 106k). Larger blocks (L4) remain the
  wall for SAC (295k+; s1 never left) and TD-MPC2 (223–269k). 15-of-20 promotion slowed
  Dreamer to L6 (531–704k vs v3's 409k at 7-of-10), but all three Dreamer seeds got there.
- PPO clears L1 on every seed, then stalls on small blocks for ~560k transitions (L2 0–5%).
- Failure styles: Dreamer s2 freezes at gaps (12/20 L6 timeouts), TD-MPC2 falls in,
  SAC times out upright, PPO falls on the first block.
- Seed spread is large: Dreamer s2 and TD-MPC2 s0 are the weak seeds; judge on ≥ 3 seeds.
- `biped-tdmpc2-v4-jacobian-s0` (tanh-Jacobian entropy, the first s0; [tdmpc2](tdmpc2.md)):
  same seed, 4.7 s on L1 vs 8.5 s, but 0/20 on L2 vs 16/20, and stuck on L2 for 512k
  transitions. The official form is now the default; s0 was retrained.
- Continuations: +1.57M transitions from level 6 (`start_level`; weights only, fresh
  optimizer and replay). Budget was the limit for both:

  | Job | Hours | L4 | L5 | L6 | L7 | μ ½ | heavy-weak | pit 0.45 | pit 0.65 | Reached |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | `biped-dreamer-v4-s0` (source) | 0.81 | 17 | 13 | 2 | 0 | 19 | 20 | 1 | 0 | L6 |
  | `biped-dreamer-v4-long-s0` | +1.63 | 19 | 17 | **18** | **4** | 20 | 18 | **20** | **17** | L7 at +757k |
  | `biped-tdmpc2-v4-s1` (source) | 1.82 | 17 | 9 | 4 | 0 | 11 | 16 | 4 | 2 | L6 |
  | `biped-tdmpc2-v4-long-s1` | +3.64 | 17 | 8 | **11** | **2** | 9 | 13 | **9** | **11** | L7 at +760k |

  Successes / 20. The first level 7 crossings; both reached L7 at ~760k extra transitions.
  Pits are never trained on; learning deep gaps (L6–L7) transferred to them (Dreamer almost
  completely). TD-MPC2 without MPPI: L6 5, L7 1, pits 8 / 6. Neither forgot L1–L4.
- Highlight videos: `data/highlights/`.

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
