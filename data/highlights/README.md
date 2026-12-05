# Highlights

Copies of interesting v4 renders (Snakemake builds the originals under
`data/jobs/{job}/render/`; rebuild one with `just build <that path> --rerun-triggers mtime`).

| Video | What | Source |
| --- | --- | --- |
| `01-tdmpc2-s1-nml-wide-pit.mp4` | TD-MPC2 s1 crosses the never-seen 0.65 m No Man's Land pit (2/20 overall) | `biped-tdmpc2-v4-s1/render/ood-nml-wide-seed1011.mp4` |
| `02-tdmpc2-s1-nml-wide-pit-no-mpc.mp4` | Same checkpoint, policy prior only (no MPPI planning), also crosses | `biped-tdmpc2-v4-s1/render/nompc-ood-nml-wide-seed1000.mp4` |
| `03-tdmpc2-s1-nml-medium-pit.mp4` | TD-MPC2 s1 crosses the 0.45 m pit in 6.2 s (4/20 overall) | `biped-tdmpc2-v4-s1/render/ood-nml-medium-seed1003.mp4` |
| `04-dreamer-s0-nml-medium-pit.mp4` | DreamerV3's single pit crossing (1/20), same course as 03 | `biped-dreamer-v4-s0/render/ood-nml-medium-seed1003.mp4` |
| `05-tdmpc2-s1-level-6-deep-gaps.mp4` | TD-MPC2 s1 clears level 6's deep gaps (4/20 overall) | `biped-tdmpc2-v4-s1/render/level-6-seed1000.mp4` |
| `06-dreamer-s0-level-6-deep-gaps.mp4` | DreamerV3 on level 6, 9.7 s | `biped-dreamer-v4-s0/render/level-6-seed1013.mp4` |
| `07-sac-s2-level-6-deep-gaps.mp4` | SAC on the same course as 06: slower and more cautious, 17 s | `biped-sac-v4-s2/render/level-6-seed1013.mp4` |
| `08-dreamer-s0-level-5.mp4` | DreamerV3 on level 5's blocks, steps, and trenches (13/20 overall) | `biped-dreamer-v4-s0/render/level-5-seed1013.mp4` |
| `09-tdmpc2-s0-level-7-furthest.mp4` | Furthest level 7 attempt by any v4 model: 5.4 m of 8 before falling | `biped-tdmpc2-v4-s0/render/level-7-seed1004.mp4` |
| `10-tdmpc2-jacobian-s0-level-1-sprint.mp4` | The tanh-Jacobian ablation sprints 8 m in 4.7 s, then fails on any block | `biped-tdmpc2-v4-jacobian-s0/render/level-1-seed1000.mp4` |
| `11-tdmpc2-s0-level-1-official.mp4` | Same seed, official entropy: 8.5 s, and 16/20 on level 2 | `biped-tdmpc2-v4-s0/render/level-1-seed1000.mp4` |
| `12-dreamer-s0-heavy-weak.mp4` | DreamerV3 on held-out physics: 25% heavier, 25% weaker motors (20/20) | `biped-dreamer-v4-s0/render/ood-heavy-weak-seed1000.mp4` |
| `13-dreamer-long-s0-level-7.mp4` | First level 7 crossing: DreamerV3 after +1.57M transitions from level 6 (4/20) | `biped-dreamer-v4-long-s0/render/level-7-seed1008.mp4` |
| `14-dreamer-long-s0-nml-wide-pit.mp4` | Same continuation crosses the held-out 0.65 m pit (17/20, vs 0/20 before) | `biped-dreamer-v4-long-s0/render/ood-nml-wide-seed1002.mp4` |
| `15-tdmpc2-long-s1-level-7.mp4` | TD-MPC2 continuation crosses level 7 in 6.2 s, hopping between deep-gap islands (2/20) | `biped-tdmpc2-v4-long-s1/render/level-7-seed1004.mp4` |
| `16-tdmpc2-long-s1-nml-wide-pit.mp4` | TD-MPC2 continuation crosses the held-out 0.65 m pit (11/20, vs 2/20 before) | `biped-tdmpc2-v4-long-s1/render/ood-nml-wide-seed1000.mp4` |
