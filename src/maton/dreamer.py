"""Small training harness around the pinned, unmodified DreamerV3 agent."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from importlib.resources import files
import json
from pathlib import Path
import pickle
import sys
import time
import types
from typing import Any, Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from maton import sessions
from maton.training import TrainingConfig, environment_step, resolve_symmetry, select_environments, training_devices
from maton.curriculum import CurriculumProgress

UPSTREAM_COMMIT = "e01491fad6434b2245a3b8ca201dd7faedcc458c"
LOG_EVERY_UPDATES = 64  # update-loss rows in metrics.jsonl; every episode is still logged
WINDOW = 2048  # transitions summarised per metrics row in continual training, which has no episodes


@dataclass(frozen=True)
class DreamerConfig:
    batch_size: int = 1
    batch_length: int = 8
    train_every: int = 16
    replay_size: int = 2048
    hidden: int = 32
    deter: int = 64
    stoch: int = 4
    classes: int = 4
    imag_length: int = 5
    layers: int = 3  # MLP depth of encoder, decoder, policy, and value (upstream: 3)
    blocks: int = 8  # RSSM block-diagonal groups (upstream: 8)
    platform: str = "cpu"
    policy_minstd: float = 0.1
    policy_maxstd: float = 1.0
    optimizer_warmup: int = 0
    learning_rate: float | None = None  # None shares training.learning_rate
    num_envs: int = 1
    multi_device: bool | None = None  # automatic GPU selection; policy and MJX use the first device

    def __post_init__(self):
        for name in ("batch_size", "batch_length", "train_every", "replay_size", "hidden", "deter", "stoch", "classes", "imag_length", "layers", "blocks", "num_envs"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"dreamer.{name} must be positive")
        if self.batch_length < 2 or self.replay_size < self.batch_length * self.batch_size:
            raise ValueError("Dreamer needs batch_length >= 2 and enough replay capacity")
        if type(self.optimizer_warmup) is not int or self.optimizer_warmup < 0:
            raise ValueError("Dreamer optimizer_warmup must be a nonnegative integer")
        if self.learning_rate is not None and not 0 < self.learning_rate < float("inf"):
            raise ValueError("Dreamer learning_rate must be finite and positive")
        if not (0 < self.policy_minstd <= self.policy_maxstd < float("inf")):
            raise ValueError("Dreamer policy standard deviations must be finite, positive, and ordered")
        if self.deter % self.blocks or self.hidden % self.blocks:
            raise ValueError("Dreamer deter and hidden must be divisible by blocks")
        if self.train_every % self.num_envs:
            raise ValueError("dreamer.train_every must be divisible by num_envs")


class _JaxCompat:
    def __getattr__(self, name):
        return getattr(jax, name)

    @staticmethod
    def jit(fun, *args, **kwargs):
        names = ("in_shardings", "out_shardings", "static_argnums",
                 "static_argnames", "donate_argnums", "donate_argnames")
        return jax.jit(fun, **dict(zip(names, args)), **kwargs)


def _runtime() -> tuple[Any, Any, Any]:
    # Upstream find_packages() omits its envs namespace. We supply our own env;
    # register only this unused namespace so the wheel's embodied import works.
    if "embodied.envs" not in sys.modules:
        sys.modules["embodied.envs"] = types.ModuleType("embodied.envs")
    import elements
    import embodied
    from dreamerv3.agent import Agent
    import embodied.jax.agent as agent_module
    import embodied.jax.transform as transform_module
    import embodied.jax.internal as internal_module
    # JAX 0.8 made jit options keyword-only; upstream still passes these
    # positionally. Scope this adapter to the upstream modules, never global JAX.
    proxy = _JaxCompat()
    agent_module.jax = proxy
    transform_module.jax = proxy
    internal_module.jax = proxy
    class EvaluationAgent(Agent):
        def policy(self, carry, obs, mode="train"):
            carry, action, outs = super().policy(carry, obs, mode)
            if mode == "eval":
                distribution: Any = self.pol(self.feat2tensor(carry[1]), bdims=1)
                action = {key: value.pred() for key, value in distribution.items()}
                carry = (*carry[:3], action)
            return carry, action, outs

    return elements, embodied, EvaluationAgent


def agent_config(config: DreamerConfig, training: TrainingConfig, output: Path, seed: int):
    elements, _, _ = _runtime()
    from ruamel.yaml import YAML
    defaults = YAML(typ="safe").load(files("maton").joinpath("assets/dreamer_defaults.yaml").read_text(encoding="utf-8"))["defaults"]
    defaults["jax"].update(transfer_guard=False, precompile=False, profiler=False)
    devices = training_devices(config.multi_device, config.batch_size, backend=config.platform)
    if devices:
        defaults["jax"]["train_devices"] = list(range(len(devices)))
    cfg = elements.Config(defaults).update({
        "logdir": str(output), "seed": seed, "batch_size": config.batch_size,
        "batch_length": config.batch_length, "report_length": config.batch_length,
        "replay_context": 0,
        "jax.platform": config.platform, "jax.compute_dtype": "float32",
        "jax.prealloc": False, "jax.transfer_guard": False,
        "jax.precompile": False, "jax.profiler": False,
        "agent.dyn.rssm.deter": config.deter,
        "agent.dyn.rssm.hidden": config.hidden,
        "agent.dyn.rssm.stoch": config.stoch,
        "agent.dyn.rssm.classes": config.classes,
        "agent.dyn.rssm.blocks": config.blocks,
        "agent.*.units": config.hidden,
        "agent.enc.simple.units": config.hidden,
        "agent.dec.simple.units": config.hidden,
        "agent.enc.simple.layers": config.layers, "agent.dec.simple.layers": config.layers,
        "agent.policy.layers": config.layers, "agent.value.layers": config.layers,
        "agent.policy.minstd": config.policy_minstd,
        "agent.policy.maxstd": config.policy_maxstd,
        "agent.imag_length": config.imag_length,
        "agent.opt.lr": training.learning_rate if config.learning_rate is None else config.learning_rate, "agent.opt.warmup": config.optimizer_warmup,
        "agent.report": False,
    })
    return elements.Config(**cfg.agent, logdir=cfg.logdir, seed=cfg.seed, jax=cfg.jax,
                           batch_size=cfg.batch_size, batch_length=cfg.batch_length,
                           replay_context=0, report_length=cfg.report_length,
                           replica=0, replicas=1)


def _spaces(obs_size: int, action_size: int):
    elements, _, _ = _runtime()
    obs = {"vector": elements.Space(np.float32, (obs_size,)),
           "reward": elements.Space(np.float32),
           **{k: elements.Space(bool) for k in ("is_first", "is_last", "is_terminal")}}
    return obs, {"action": elements.Space(np.float32, (action_size,), -1, 1)}


def _observation(vector, *, reward: ArrayLike = 0.0, first: ArrayLike = False,
                 last: ArrayLike = False, terminal: ArrayLike = False):
    vector = np.asarray(vector, np.float32)
    shape = vector.shape[:-1]
    return {"vector": vector, "reward": np.broadcast_to(np.asarray(reward, np.float32), shape),
            "is_first": np.broadcast_to(first, shape), "is_last": np.broadcast_to(last, shape),
            "is_terminal": np.broadcast_to(terminal, shape)}


def _save(agent, path: Path, config: DreamerConfig, training: TrainingConfig, obs_size: int, action_size: int,
          seed: int, step: int, curriculum: CurriculumProgress):
    agent_state = agent.save()
    for name, value in agent_state["params"].items():
        if not np.isfinite(np.asarray(value)).all():
            raise FloatingPointError(f"Nonfinite Dreamer checkpoint parameter {name}")
    payload = {"agent": agent_state, "config": asdict(config), "obs_size": obs_size,
               "training": asdict(training),
               "curriculum": curriculum.snapshot(),
               "action_size": action_size, "seed": seed, "step": step,
               "upstream_commit": UPSTREAM_COMMIT}
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as file:
        pickle.dump(payload, file, protocol=5)
    temporary.replace(path)


class DreamerPolicy:
    """Recurrent seeded evaluation policy; call reset() between episodes."""
    def __init__(self, agent, action_counter: int = 0, curriculum_level: int = 0):
        self.agent = agent
        self.curriculum_level = curriculum_level
        self.action_counter = action_counter
        self.reset()

    def reset(self):
        self.carry = self.agent.init_policy(1)
        self.first = True
        # Posterior RSSM samples still use randomness during evaluation. Reset
        # that counter so each evaluation episode is reproducible.
        self.agent.n_actions.value = self.action_counter

    def __call__(self, observation):
        obs = _observation(observation, first=self.first)
        batch = {k: v[None] for k, v in obs.items()}
        self.carry, action, _ = self.agent.policy(self.carry, batch, mode="eval")
        self.first = False
        return np.clip(np.asarray(action["action"][0], np.float32), -1, 1)


def load_agent(checkpoint: Path | str) -> DreamerPolicy:
    """Load a trusted local checkpoint (pickle); use reset() for each episode."""
    checkpoint = Path(checkpoint)
    with checkpoint.open("rb") as file:
        payload = pickle.load(file)
    if payload["upstream_commit"] != UPSTREAM_COMMIT:
        raise ValueError("Checkpoint belongs to another DreamerV3 revision")
    # Checkpoints saved before `layers`/`blocks` existed were trained with 1 layer and 4 blocks.
    config = DreamerConfig(**{"layers": 1, "blocks": 4} | payload["config"])
    # Evaluate wherever JAX runs (the workflow may choose the CPU), on one device.
    config = replace(config, platform=jax.default_backend(), multi_device=False)
    training = TrainingConfig(**payload["training"])
    _, _, Agent = _runtime()
    obs, act = _spaces(payload["obs_size"], payload["action_size"])
    agent = Agent(obs, act, agent_config(config, training, checkpoint.parent, payload["seed"]))
    agent.load(payload["agent"])
    return DreamerPolicy(agent, curriculum_level=payload["curriculum"]["level"])


def _save_resume(agent, output: Path, host: dict[str, Any]) -> None:
    folder = sessions.directory(output)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "agent.tmp").open("wb") as file:
        pickle.dump(agent.save(), file, protocol=5)
    (folder / "agent.tmp").replace(folder / "agent.pkl")
    (folder / "state.json").write_text(json.dumps(host, indent=2) + "\n")


def train(env: Any, config: DreamerConfig, training: TrainingConfig, output: Path, seed: int = 0,
          pause: Callable[[int], bool] = sessions.never, checkpoint: Path | None = None):
    """Collect MJX transitions and optimize upstream world model and actor/value. Resumes
    weights, optimizer, counters, and curriculum from `output/resume`; replay starts empty.

    Continual environments never reset: replay is kept across regimes, and progress is
    logged per window of transitions."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    envs = config.num_envs
    if training.steps % envs:
        raise ValueError("training.steps must be divisible by num_envs")
    symmetry = resolve_symmetry(env, training)
    continual = getattr(getattr(env, "config", None), "continual", False)
    _, embodied, Agent = _runtime()
    key = jax.random.key(seed)
    key, reset_key = jax.random.split(key)
    curriculum = CurriculumProgress(env.curriculum, level=training.start_level - 1)
    reset = jax.vmap(env.reset, in_axes=(0, None))
    observe = jax.vmap(env.observation)
    step_fn = jax.vmap(lambda state, action: environment_step(env, state, action))

    def reset_batch(key, level):
        keys = key[None] if envs == 1 else jax.random.split(key, envs)
        return reset(keys, level)

    @jax.jit
    def reset_all(key, level):
        states = reset_batch(key, level)
        return states, observe(states)

    @jax.jit
    def reset_finished(states, done, key, level):
        states = select_environments(done, reset_batch(key, level), states)
        return states, observe(states)

    @jax.jit
    def advance(states, actions):
        states = step_fn(states, actions)
        travel = (states.dx, states.fallen) if continual else ()
        return states, (observe(states), states.reward, states.done, states.terminated, states.success, states.level,
                        travel)

    states, vector = reset_all(reset_key, curriculum.level)
    obs_size = vector.shape[-1]
    obs_space, act_space = _spaces(obs_size, env.action_size)
    agent = Agent(obs_space, act_space, agent_config(config, training, output, seed))
    if checkpoint is not None and not sessions.resuming(output):
        with checkpoint.open("rb") as file:
            payload = pickle.load(file)
        if payload["upstream_commit"] != UPSTREAM_COMMIT:
            raise ValueError("Checkpoint belongs to another DreamerV3 revision")
        if (payload["obs_size"], payload["action_size"]) != (obs_size, env.action_size):
            raise ValueError("Continuation checkpoint observation/action dimensions differ")
        fresh = agent.save()
        loaded = payload["agent"]["params"]
        if fresh["params"].keys() != loaded.keys():
            raise ValueError("Continuation checkpoint model structure differs")
        for name, value in fresh["params"].items():
            if np.shape(value) != np.shape(loaded[name]):
                raise ValueError(f"Continuation checkpoint parameter shape differs: {name}")
            if "opt" not in name.split("/"):
                fresh["params"][name] = loaded[name]
        agent.load(fresh)

    def new_replay():
        return embodied.Replay(length=config.batch_length, capacity=config.replay_size, seed=seed)

    replay = new_replay()
    batches = None
    discard_prefetch = False
    train_carry = agent.init_train(config.batch_size)
    policy_carry = agent.init_policy(envs)
    episode_return = np.zeros(envs)
    episodes, updates, step, prior_seconds = 0, 0, 0, 0.0
    window = {"reward": 0.0, "dx": 0.0, "fallen": 0, "steps": 0}  # summed over workers
    last: dict[str, Any] | None = None  # newest episode or window row
    resumed = sessions.resuming(output)
    if resumed:
        host = json.loads((sessions.directory(output) / "state.json").read_text())
        with (sessions.directory(output) / "agent.pkl").open("rb") as file:
            agent.load(pickle.load(file))
        step, episodes, updates, prior_seconds = host["step"], host["episodes"], host["updates"], host["seconds"]
        curriculum.restore(host["curriculum"])
        window, last = host.get("window", window), host.get("last")
        key = sessions.unkeys(jnp.asarray(host["key"], jnp.uint32))
        key, reset_key = jax.random.split(key)
        states, vector = reset_all(reset_key, curriculum.level)
        if continual:
            # The regime schedule counts actions over the whole lifetime, not since this reset.
            states = eqx.tree_at(lambda s: s.steps, states, jnp.full_like(states.steps, step // envs))
        print(f"Dreamer: resuming at {step}/{training.steps} transitions with empty replay", flush=True)
    sym_rng = np.random.default_rng(seed + step)

    def sample_sequence():
        seq = replay.sample(config.batch_size)
        if symmetry is None:
            return seq
        obs_perm, act_perm = symmetry
        seq = dict(seq)
        vec = seq["vector"]
        act = seq["action"]
        if vec.ndim == 2:
            if sym_rng.random() < 0.5:
                seq["vector"] = vec[:, obs_perm]
                seq["action"] = act[:, act_perm]
        else:
            mask = sym_rng.random(vec.shape[0]) < 0.5
            if mask.any():
                vec = vec.copy()
                act = act.copy()
                vec[mask] = vec[mask][:, :, obs_perm]
                act[mask] = act[mask][:, :, act_perm]
                seq["vector"] = vec
                seq["action"] = act
        return seq

    stream = embodied.streams.Consec(
        embodied.streams.Stateless(sample_sequence),
        length=config.batch_length, consec=1, prefix=0, contiguous=True)
    started = time.perf_counter()
    obs = _observation(vector, first=True)

    def record_rows(obs, actions, extras, workers):
        rows = {**obs, "action": actions, **extras}
        for index in workers:
            replay.add({k: v[index] for k, v in rows.items()}, worker=int(index))

    def save_checkpoint() -> None:
        _save_resume(agent, output, dict(step=step, episodes=episodes, updates=updates,
                                         seconds=prior_seconds + time.perf_counter() - started,
                                         key=np.asarray(sessions.keys(key)).tolist(),
                                         curriculum=curriculum.state(), window=window, last=last))

    def log_window(metrics) -> None:
        """Write and clear the open window. Rates make partial windows comparable to full ones."""
        nonlocal last
        if not window["steps"]:
            return
        seconds = window["steps"] * env.config.timestep * env.config.frame_skip
        last = {"step": step, "window_return": window["reward"] / window["steps"] * (WINDOW / envs),
                "mean_speed": window["dx"] / seconds, "fallen_fraction": window["fallen"] / window["steps"],
                "regime": curriculum.level, "regime_name": env.curriculum.levels[curriculum.level].name,
                "curriculum": curriculum.snapshot()}
        metrics.write(json.dumps(last) + "\n")
        metrics.flush()
        window.update(reward=0.0, dx=0.0, fallen=0, steps=0)

    metrics_file = output / "metrics.jsonl"
    with metrics_file.open("a" if resumed else "w") as metrics:
        while step < training.steps:
            if obs["is_last"].any():
                # Record the last observation before starting a fresh sequence for that worker.
                _, actions, extras = agent.policy(policy_carry, obs, mode="train")
                done = obs["is_last"]
                record_rows(obs, actions["action"], extras, np.flatnonzero(done))
                key, reset_key = jax.random.split(key)
                states, vector = reset_finished(states, done, reset_key, curriculum.level)
                obs = _observation(vector, first=done, reward=np.where(done, 0, obs["reward"]))
            policy_carry, actions, extras = agent.policy(policy_carry, obs, mode="train")
            actions = np.asarray(actions["action"], np.float32)
            record_rows(obs, actions, extras, range(envs))
            states, result = advance(states, actions)
            vector, reward, done, terminated, success, level, travel = jax.device_get(result)
            step += envs
            obs = _observation(vector, reward=reward, last=done, terminal=terminated)
            episode_return += reward
            prior_efficiency = curriculum.efficiency_weight
            for index in np.flatnonzero(done):
                episodes += 1
                curriculum.record(bool(success[index]), int(level[index]))
                last = {"step": step, "episode_return": float(episode_return[index]), "episodes": episodes,
                        "success": bool(success[index]), "episode_level": int(level[index]),
                        "curriculum": curriculum.snapshot()}
                metrics.write(json.dumps(last) + "\n")
                episode_return[index] = 0.0
            if continual:
                dx, fallen = travel
                window["reward"] += float(reward.sum())
                window["dx"] += float(dx.sum())
                window["fallen"] += int(fallen.sum())
                window["steps"] += envs
                regime = int(level[0])  # every worker follows the same schedule
                # Each row covers one regime, so a switch closes the window early.
                if regime != curriculum.level or step // WINDOW > (step - envs) // WINDOW:
                    log_window(metrics)
                curriculum.level = regime
            # A continual lifetime keeps its replay and workers when the regime's reward changes.
            if not continual and curriculum.efficiency_weight != prior_efficiency:
                # Switch all workers to the new objective and sample only its rewards.
                replay = new_replay()
                discard_prefetch = batches is not None
                key, reset_key = jax.random.split(key)
                states, vector = reset_all(reset_key, curriculum.level)
                policy_carry = agent.init_policy(envs)
                episode_return[:] = 0.0
                obs = _observation(vector, first=True)
            if len(replay) >= config.batch_size and step % config.train_every == 0:
                if batches is None:
                    batches = iter(agent.stream(stream))
                if discard_prefetch:
                    # The stream may have queued one batch before replay was replaced.
                    batches.load(batches.save())
                    discard_prefetch = False
                train_carry, _, mets = agent.train(train_carry, next(batches))
                updates += 1
                record: dict[str, int | float] = {"step": step, "updates": updates}
                for name, value in mets.items():
                    array = np.asarray(value)
                    if np.issubdtype(array.dtype, np.number) and not np.isfinite(array).all():
                        raise FloatingPointError(f"Nonfinite Dreamer metric {name}")
                    if array.ndim == 0 and np.issubdtype(array.dtype, np.number):
                        record[name] = float(array)
                # One row per update would reach ~100 MB per biped run, past GitHub's file limit.
                if updates == 1 or updates % LOG_EVERY_UPDATES == 0:
                    metrics.write(json.dumps(record) + "\n")
                    metrics.flush()
            if training.checkpoint_due(step - envs, step):
                _save(agent, output / f"dreamer-{step:08d}.pkl", config, training, obs_size, env.action_size, seed, step, curriculum)
                save_checkpoint()
                print(f"Dreamer {step}/{training.steps}: updates={updates} episodes={episodes} "
                      f"level={curriculum.level + 1}", flush=True)
            if step < training.steps and pause(step):
                save_checkpoint()
                break
        if step >= training.steps:
            log_window(metrics)
            _save(agent, output / "dreamer.pkl", config, training, obs_size, env.action_size, seed, training.steps, curriculum)
    summary = {"steps": step, "complete": step >= training.steps, "updates": updates, "episodes": episodes,
               "seconds": prior_seconds + time.perf_counter() - started,
               "checkpoint": str(output / "dreamer.pkl"), "upstream_commit": UPSTREAM_COMMIT,
               "curriculum": curriculum.snapshot(), "last": last}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


Config = DreamerConfig
