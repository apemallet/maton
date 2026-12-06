# PPO baseline

- Equinox actor and critic: two 64-unit tanh hidden layers; four tanh-normal joint actions.
- Clipped PPO, GAE, normalized batch advantages.
- Separate Adam optimizers for the actor (with `log_std`) and the critic, each with its own
  `max_grad_norm` clip: critic gradients from large returns cannot shrink actor steps.
- True terminations stop value bootstrap. Time limits bootstrap from the final observation; both stop the GAE trace.
- Entropy regularization uses the underlying Gaussian entropy; `initial_std` sets initial exploration around the actor mean.
- `configs/jobs/smoke-ppo.toml` checks integration. `biped-ppo-v4.toml` trains three seeds with a larger walking budget.

`[training]` sets the transition budget, learning rate, and checkpoint interval.
PPO saves at completed rollout updates; numbered filenames use transition counts.

Falls and pit entries remain live until recovery, finish, or timeout.
Curriculum promotion counts upright course finishes across environments. In-flight
episodes finish on their assigned level; old-level completions cannot promote the next.
Metrics and checkpoint metadata include curriculum progress.
`metrics.csv` logs one row per update: `episodes` and `episode_return_mean` cover only the
episodes finished during that rollout, like the off-policy trainers.

Training writes `metrics.csv`, `summary.json`, `policy.eqx`, and numbered inference
snapshots in `checkpoints/`. Every snapshot has JSON model metadata.
`load_agent(path)` (run directory or snapshot) returns the evaluation controller;
`load_policy(path)` plus `action(policy, obs)` give the raw network and deterministic action. Snapshots contain model weights only;
resumable state (with optimizer) lives in `resume/`.
