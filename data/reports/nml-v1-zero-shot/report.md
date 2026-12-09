# NML v1 zero-shot

Final v4 seed-0 checkpoints, evaluated locally on CPU. Each method ran 10 matched
terrain seeds (1000–1009) on the 8.25 m NML v1 level-1 course with a 0.85 m pit,
nominal physics, and a 40.96 s time limit. TD-MPC2 used its planner.

| Method | Course finishes | Upright past the pit | Mean final distance | Trial data | Replay |
| --- | ---: | ---: | ---: | --- | --- |
| PPO | 0/10 | 0/10 | 2.54 m | [Summary](../../jobs/zero-shot/biped-ppo-v4-nml-v1-s0/zero-shot/nml-v1/summary.json) |  |
| SAC | 0/10 | 0/10 | 3.89 m | [Summary](../../jobs/zero-shot/biped-sac-v4-nml-v1-s0/zero-shot/nml-v1/summary.json) |  |
| DreamerV3 | 0/10 | 1/10 (seed 1000) | 3.08 m | [Summary](../../jobs/zero-shot/biped-dreamer-v4-nml-v1-s0/zero-shot/nml-v1/summary.json) | [seed1000](../../jobs/zero-shot/biped-dreamer-v4-nml-v1-s0/render/nml-v1-seed1000.mp4) |
| TD-MPC2 | 0/10 | 1/10 (seed 1007) | 3.50 m | [Summary](../../jobs/zero-shot/biped-tdmpc2-v4-nml-v1-s0/zero-shot/nml-v1/summary.json) | [seed1007](../../jobs/zero-shot/biped-tdmpc2-v4-nml-v1-s0/render/nml-v1-seed1007.mp4) |

A pit exit counts when the torso reaches the far edge at 4.55 m with the
environment's upright height and pitch thresholds satisfied. Course finishes
use the environment's success flag.
