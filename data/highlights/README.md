# Highlights

Copies of interesting renders (Snakemake builds the originals under
`data/jobs/{job}/render/`; rebuild one with `just build <that path> --rerun-triggers mtime`).

## v4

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

## Head hitters v2

Long-course (16–30 m), OOD, and curriculum clips from `head-hitters-v2/dreamer-extended-s0` (4.19M transitions, completed all 8 levels) and `head-hitters-v2/dreamer-s0` (2.10M transitions).

| Video | What | Source |
| --- | --- | --- |
| `17-hhv2-dreamer-ext-gauntlet.mp4` | DreamerV3 extended clears the 30 m `gauntlet` in 33.1 s (3/5): elevated bumpy tunnel, duck-then-leap, chasm islands, summit roof, and low-clearance finale | `head-hitters-v2/dreamer-extended-s0/render/gauntlet-seed1001.mp4` |
| `18-hhv2-dreamer-ext-gauntlet-fail.mp4` | Same 30 m `gauntlet` (failure): clears the tunnel and duck-then-leap before falling in the 0.55 m chasm at 16.7 m | `head-hitters-v2/dreamer-extended-s0/render/gauntlet-seed1000.mp4` |
| `19-hhv2-dreamer-ext-limbo-parkour.mp4` | Clears 24 m `limbo-parkour` in 30.0 s (5/5): progressive roofs (1.00 m down to 0.87 m) over blocks, shallow trench, and a 0.48 m gap right after a crouch | `head-hitters-v2/dreamer-extended-s0/render/limbo-parkour-seed1001.mp4` |
| `20-hhv2-dreamer-ext-sky-bridges.mp4` | Single full crossing (1/5) of 24 m `sky-bridges` in 30.2 s: 14 deep chasms (0.42–0.60 m) between stepped islands with 3 overhead beams | `head-hitters-v2/dreamer-extended-s0/render/sky-bridges-seed1001.mp4` |
| `21-hhv2-dreamer-ext-sky-bridges-fail.mp4` | `sky-bridges` failure: crosses seven chasm islands and two overhead beams to 12.6 m before slipping off the eighth landing | `head-hitters-v2/dreamer-extended-s0/render/sky-bridges-seed1002.mp4` |
| `22-hhv2-dreamer-ext-long-treacherous.mp4` | Clears 24 m procedural `long-treacherous` (3x training length) in 26.0 s (4/20): 7 head-hitters, 8 blocks, 7 deep gaps, 0.55 m elevation swing | `head-hitters-v2/dreamer-extended-s0/render/long-treacherous-seed1017.mp4` |
| `23-hhv2-dreamer-ext-long-treacherous-fail.mp4` | Near-miss on 24 m `long-treacherous`: clears 14 deep gaps and 3 head-hitters out to 19.4 m before falling | `head-hitters-v2/dreamer-extended-s0/render/long-treacherous-seed1004.mp4` |
| `24-hhv2-dreamer-ext-long-limbo.mp4` | Ducks under 17 low head-hitters (0.92–1.00 m) over 24 m in 20.0 s (`long-limbo`, 10/10) | `head-hitters-v2/dreamer-extended-s0/render/long-limbo-seed1004.mp4` |
| `25-hhv2-dreamer-ext-extreme-chaos.mp4` | Furthest OOD push on 24 m `extreme-chaos` (0/15): navigates 0.68 m gaps and 0.89 m head-hitters out to 14.8 m | `head-hitters-v2/dreamer-extended-s0/render/extreme-chaos-seed1006.mp4` |
| `26-hhv2-dreamer-ext-level-6-head-hitters.mp4` | Level 6 `head-hitters` (0.94–1.02 m): ducks cleanly under 5 head-hitters in 6 slots in 6.0 s (20/20) | `head-hitters-v2/dreamer-extended-s0/render/level-6-seed1001.mp4` |
| `27-hhv2-dreamer-ext-level-8-treacherous.mp4` | Level 8 `treacherous-terrain`: clears 4 deep gaps, block, and head-hitter in 7.4 s (10/20) | `head-hitters-v2/dreamer-extended-s0/render/level-8-seed1004.mp4` |
| `28-hhv2-dreamer-ext-level-8-fail.mp4` | Level 8 `treacherous-terrain` failure: stumbles and falls at 4.5 m | `head-hitters-v2/dreamer-extended-s0/render/level-8-seed1017.mp4` |
| `29-hhv2-dreamer-ext-duck-heavy-weak.mp4` | Held-out physics on 16 m `duck`: 25% heavier and 25% weaker motors clears both roofs and blocks in 28.6 s (5/5) | `head-hitters-v2/dreamer-extended-s0/render/duck-heavy-weak-seed1003.mp4` |
| `30-hhv2-dreamer-ext-gaps.mp4` | Crosses all 11 deep gaps on 16 m `gaps` in 14.9 s (5/5) | `head-hitters-v2/dreamer-extended-s0/render/gaps-seed1001.mp4` |
| `31-hhv2-dreamer-ext-duck.mp4` | Clears 16 m `duck` (two long roofs with blocks under the second) in 12.7 s (5/5) | `head-hitters-v2/dreamer-extended-s0/render/duck-seed1000.mp4` |
| `32-hhv2-dreamer-s0-level-7.mp4` | Base `dreamer-s0` (2.10M) single crossing on level 7 `dangerous-gaps` in 8.4 s (1/20) | `head-hitters-v2/dreamer-s0/render/level-7-seed1017.mp4` |
