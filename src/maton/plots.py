"""Training curves (return and curriculum level against transitions) and multi-seed
evaluation comparisons."""

import csv
import json
from pathlib import Path
import re

import numpy as np

# Reference data-viz palette (light): one series per panel, recessive grid and axes.
SURFACE, INK, MUTED, GRID, SERIES = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"


def training_curve(folder: Path) -> dict[str, np.ndarray]:
    """Points with a completed-episode return, normalized across the trainers' metric files.
    PPO: one CSV row per update. SAC/TD-MPC2: one JSONL row per log window.
    Dreamer: one JSONL row per episode, interleaved with loss rows (skipped).

    Continual runs have no episodes: their points are windows, with `speeds` (m/s, empty
    otherwise), window returns, and the active regime as the level."""
    steps, returns, levels, episode_levels, speeds = [], [], [], [], []
    windows = []
    if (folder / "metrics.csv").exists():
        with (folder / "metrics.csv").open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if int(row["episodes"]) > 0:
                    steps.append(int(row["steps"]))
                    returns.append(float(row["episode_return_mean"]))
                    levels.append(int(row["curriculum_level"]))
                    episode_levels.append(levels[-1])
    else:
        for line in (folder / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("episode_return") is not None:
                steps.append(int(row.get("steps", row.get("step"))))
                returns.append(float(row["episode_return"]))
                levels.append(int(row["curriculum"]["level"]))
                episode_levels.append(int(row.get("episode_level", levels[-1])))
            elif row.get("window_return") is not None:
                windows.append(row)
    if not steps:
        for row in windows:
            steps.append(int(row["step"]))
            returns.append(float(row["window_return"]))
            levels.append(int(row["regime"]))
            episode_levels.append(levels[-1])
            speeds.append(float(row["mean_speed"]))
    return dict(steps=np.array(steps, int), returns=np.array(returns, float),
                levels=np.array(levels, int), episode_levels=np.array(episode_levels, int),
                speeds=np.array(speeds, float))


def _subtitle(folder: Path, window: int) -> str:
    parts = []
    path = folder / "progress.json"
    if path.exists():
        log = json.loads(path.read_text(encoding="utf-8"))
        devices = sorted({session["device"] for session in log["sessions"]})
        sessions = len(log["sessions"])
        parts += [log["algorithm"], f"{log['hours']:.2f} h over {sessions} session{'s' if sessions != 1 else ''} "
                                    f"on {' + '.join(devices)}"]
    parts.append("dots: raw" + (f"; line: mean of {window}" if window > 1 else ""))
    return "  ·  ".join(parts)


def plot_training(folder: Path, output: Path, title: str | None = None) -> Path:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    curve = training_curve(folder)
    continual = len(curve["speeds"]) > 0
    x, y = curve["steps"], curve["speeds" if continual else "returns"]
    if not len(x):
        raise ValueError(f"{folder}: no completed episodes to plot")
    window = max(1, len(y) // 25)

    figure = Figure(figsize=(8, 5.2), dpi=150, facecolor=SURFACE)
    FigureCanvasAgg(figure)
    top, bottom = figure.subplots(2, 1, sharex=True, gridspec_kw=dict(height_ratios=(2, 1), hspace=0.12))
    top.scatter(x, y, s=8, color=SERIES, alpha=0.22, linewidths=0)
    if window > 1:
        top.plot(x[window - 1:], np.convolve(y, np.ones(window) / window, mode="valid"), color=SERIES, lw=2)
    else:
        top.plot(x, y, color=SERIES, lw=2)
    bottom.step(x, curve["levels"] + 1, where="post", color=SERIES, lw=2)  # 1-based, as in `just status`
    if continual:
        bottom.set_ylim(0.5, curve["levels"].max() + 1.5)  # integer ticks even before the first switch
        for change in x[1:][np.diff(curve["levels"]) != 0]:
            for axes in (top, bottom):
                axes.axvline(change, color=MUTED, linestyle=(0, (3, 3)), lw=0.9)

    for axes in (top, bottom):
        axes.set_facecolor(SURFACE)
        axes.grid(axis="y", color=GRID, lw=0.8)
        axes.set_axisbelow(True)
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axes.spines[side].set_color(GRID)
        axes.tick_params(colors=MUTED, labelsize=9, length=0)
    top.set_ylabel("Forward speed (m/s)" if continual else "Episode return", color=MUTED, fontsize=10)
    bottom.set_ylabel("Regime" if continual else "Curriculum level", color=MUTED, fontsize=10)
    bottom.set_xlabel("Environment transitions", color=MUTED, fontsize=10)
    bottom.yaxis.set_major_locator(MaxNLocator(integer=True))
    bottom.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k" if value else "0"))
    bottom.set_xlim(left=0)
    top.set_title(title or folder.parent.name, loc="left", color=INK, fontsize=13, fontweight="bold", pad=22)
    top.text(0, 1.02, _subtitle(folder, window), transform=top.transAxes, color=MUTED, fontsize=9)

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, facecolor=SURFACE, bbox_inches="tight")
    return output


def plot_nml_return(folder: Path, output: Path, through: int) -> Path:
    """Paper figure for Dreamer on the NML curriculum."""
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MultipleLocator

    window = 250
    curve = training_curve(folder)
    keep = curve["steps"] <= through
    x = curve["steps"][keep] / 1e6
    returns = curve["returns"][keep]
    phases = curve["episode_levels"][keep]
    if not len(x):
        raise ValueError(f"{folder}: no completed episodes through {through:,} transitions")
    figure = Figure(figsize=(6.05, 2.85), facecolor="white", layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    axes.scatter(x, returns, s=2.5, color=SERIES, alpha=0.15, linewidths=0,
                 rasterized=True, label="Episode return")
    active = curve["levels"][keep]
    starts_on_hard_pit = active[0] == 3
    if starts_on_hard_pit and through >= 425_000:
        axes.axvline(0.425, color="#a45416", linestyle=":", lw=1.2,
                     label="Early rise in finishes (0.425M)")
    labels = ("0.25 m", "0.45 m", "0.65 m", "0.85 m", "0.85 m + inefficiency penalty")
    changes = np.flatnonzero(np.diff(active)) + 1
    limit = through / 1e6
    edges = [0.0, *(float(x[index]) for index in changes), limit]
    mean_label = "250-episode trailing mean"
    for level, left, right in zip(active[np.r_[0, changes]], edges[:-1], edges[1:], strict=True):
        if left > 0:
            axes.axvline(left, color=MUTED, linestyle=(0, (3, 3)), lw=0.9)
        in_phase = phases == level
        phase_x, phase_returns = x[in_phase], returns[in_phase]
        if len(phase_x) >= window:
            mean = np.convolve(phase_returns, np.ones(window) / window, mode="valid")
            axes.plot(phase_x[window - 1:], mean, color="#153a61", lw=1.35, label=mean_label)
            mean_label = None
        midpoint = (left + right) / 2
        if right - left < 0.05 * limit:
            axes.annotate(labels[level], (midpoint, 1), xycoords=axes.get_xaxis_transform(),
                          xytext=(8, -12), textcoords="offset points", fontsize=8, color=INK,
                          arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.7})
        else:
            axes.text(midpoint, 1.035, labels[level], transform=axes.get_xaxis_transform(),
                      ha="center", va="bottom", fontsize=9, color=INK)

    axes.axhline(0, color="#aaa9a6", lw=0.7, zorder=0)
    axes.grid(axis="y", color=GRID, lw=0.65)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["bottom", "left"]].set_color("#a7a6a3")
    axes.tick_params(labelsize=8.5, length=3, color="#a7a6a3")
    axes.set(xlim=(0, limit), xlabel="Environment transitions (millions)", ylabel="Episode return")
    if starts_on_hard_pit:
        axes.set_ylim(bottom=0)
    axes.xaxis.set_major_locator(MultipleLocator(1))
    axes.legend(loc="lower right" if starts_on_hard_pit else "upper right",
                frameon=False, fontsize=8.5, markerscale=2.5)
    output.parent.mkdir(parents=True, exist_ok=True)
    with rc_context({"pdf.fonttype": 42}):
        figure.savefig(output, dpi=300)
    return output


def plot_curve(curve: dict, output: Path) -> Path:
    """Heatmap of success rate per level (rows) at each checkpoint (columns)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    rates = np.array([row["success_rate"] for row in curve["checkpoints"]]).T  # [level, checkpoint]
    steps = [row["steps"] for row in curve["checkpoints"]]
    figure = Figure(figsize=(1.6 + 0.9 * len(steps), 1.4 + 0.45 * len(curve["levels"])), dpi=150, facecolor=SURFACE)
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    blues = LinearSegmentedColormap.from_list("success", [SURFACE, SERIES])
    axes.imshow(rates, cmap=blues, vmin=0, vmax=1, aspect="auto")
    for (level, column), rate in np.ndenumerate(rates):
        axes.text(column, level, f"{rate:.0%}", ha="center", va="center", fontsize=8,
                  color=SURFACE if rate > 0.6 else INK)
    axes.set_xticks(range(len(steps)), [f"{step / 1000:g}k" for step in steps])
    axes.set_yticks(range(len(curve["levels"])), [f"{i + 1} {name}" for i, name in enumerate(curve["levels"])])
    axes.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in axes.spines.values():
        side.set_visible(False)
    axes.set_xlabel("Checkpoint (environment transitions)", color=MUTED, fontsize=9)
    episodes = curve["settings"]["episodes"]
    axes.set_title(f"{curve['job']}: success rate per level ({episodes} episodes each)",
                   loc="left", color=INK, fontsize=11, fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, facecolor=SURFACE, bbox_inches="tight")
    return output


# ----- multi-seed comparison ------------------------------------------------------------
LEARNERS = {"dreamer": "DreamerV3", "tdmpc2": "TD-MPC2", "sac": "SAC", "ppo": "PPO"}
NO_MPC = "TD-MPC2 (no MPC)"
ORDER = ("DreamerV3", "TD-MPC2", NO_MPC, "SAC", "PPO")
SUITES = {"id": "ID levels 1–7", "ood-physics": "OOD physics", "ood-nml": "OOD NML terrain"}
# Reference categorical slots 1-5 (light), in fixed order: color follows the learner.
COLORS: dict[str, str] = dict(zip(ORDER, ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")))


def suite(evaluation: str) -> str | None:
    """`level-N` is in-distribution; `ood-nml-*` held-out terrain; other `ood-*` physics."""
    if re.fullmatch(r"level-[1-7]", evaluation):
        return "id"
    if evaluation.startswith("ood-nml-"):
        return "ood-nml"
    return "ood-physics" if evaluation.startswith("ood-") else None


def comparison_sources(folder: Path) -> tuple[Path, Path | None, list[Path]] | None:
    """Files for one evaluated run, preferring published training metadata."""
    summaries = sorted((folder / "eval").glob("*/summary.json"))
    if not summaries:
        return None
    for training in (folder / "train", folder / "progress"):
        run, progress = training / "run.json", training / "progress.json"
        if run.is_file():
            return run, progress if progress.is_file() else None, summaries
    return None


def seed_results(jobs: Path, patterns: list[str]) -> list[dict]:
    """One row per (learner, finished job): mean success rate per suite, seed, and hours,
    from `eval/` plus `train/` (or shared `progress/`). Jobs without evaluations are skipped."""
    rows = []
    folders = sorted({folder for pattern in patterns for folder in jobs.glob(pattern)})
    for folder in folders:
        sources = comparison_sources(folder)
        if sources is None:
            continue
        run_path, progress, summaries = sources
        run = json.loads(run_path.read_text(encoding="utf-8"))
        hours = json.loads(progress.read_text(encoding="utf-8"))["hours"] if progress is not None else None
        rates: dict[str, dict[str, list[float]]] = {}
        each: dict[str, dict[str, float]] = {}
        for summary in summaries:
            name = summary.parent.name
            learner: str = LEARNERS.get(run["algorithm"]) or run["algorithm"]
            if name.startswith("nompc-"):
                learner, name = NO_MPC, name.removeprefix("nompc-")
            if (group := suite(name)) is not None:
                rate = json.loads(summary.read_text(encoding="utf-8"))["success_rate"]
                rates.setdefault(learner, {}).setdefault(group, []).append(float(rate))
                each.setdefault(learner, {})[name] = float(rate)
        for learner, groups in rates.items():
            rows.append(dict(learner=learner, job=folder.relative_to(jobs).as_posix(), seed=run["seed"],
                             hours=hours, rates={group: float(np.mean(values)) for group, values in groups.items()},
                             evaluations=each[learner]))
    return rows


def aggregate(rows: list[dict]) -> dict[str, dict[str, list[float]]]:
    """learner -> suite (and "hours") -> per-seed values, learners in ORDER."""
    result: dict[str, dict[str, list[float]]] = {}
    for learner in [*ORDER, *sorted({row["learner"] for row in rows} - set(ORDER))]:
        mine = sorted((row for row in rows if row["learner"] == learner), key=lambda row: row["seed"])
        if mine:
            result[learner] = {group: [row["rates"][group] for row in mine if group in row["rates"]]
                               for group in SUITES}
            result[learner]["hours"] = [row["hours"] for row in mine if row["hours"] is not None]
            result[learner]["seeds"] = [row["seed"] for row in mine]
    return result


def _spread(values: list[float], percent: bool) -> str:
    if not values:
        return "–"
    shown = (lambda v: f"{v:.0%}") if percent else (lambda v: f"{v:.2f}")
    mean = shown(float(np.mean(values)))
    return mean if len(values) == 1 else f"{mean} ({shown(min(values))}–{shown(max(values))})"


def comparison_table(summary: dict[str, dict[str, list[float]]]) -> str:
    """Markdown: mean success rate (min–max over seeds) per suite, and training hours."""
    header = ["Learner", "Seeds", *SUITES.values(), "Hours"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for learner, values in summary.items():
        seeds = ", ".join(f"s{int(seed)}" for seed in values["seeds"])
        hours = "same run" if learner == NO_MPC else _spread(values["hours"], percent=False)
        cells = [learner, seeds, *(_spread(values[group], percent=True) for group in SUITES), hours]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# Canonical v4 order; other evaluations follow alphabetically within their suite.
CONDITIONS = ("ood-low-friction", "ood-low-gravity", "ood-high-gravity", "ood-heavy-weak",
              "ood-nml-medium", "ood-nml-wide")
BASELINE = "level-2"  # OOD physics runs on level 2 with otherwise nominal settings


def _order(name: str) -> tuple:
    group = suite(name)
    rank = CONDITIONS.index(name) if name in CONDITIONS else len(CONDITIONS)
    number = int(name.removeprefix("level-")) if group == "id" else 0
    return (list(SUITES).index(group or "id"), number, rank, name)


def evaluation_table(rows: list[dict]) -> str:
    """Markdown, one row per evaluation and one column per learner: mean success rate
    (min–max over seeds). OOD physics cells add the mean per-seed change from nominal
    `level-2`, the same course without the physics shift."""
    learners = list(aggregate(rows))
    names = sorted({name for row in rows for name in row["evaluations"]}, key=_order)
    lines = ["| Evaluation | " + " | ".join(learners) + " |", "|" + "---|" * (len(learners) + 1)]
    for name in names:
        cells = [name]
        for learner in learners:
            mine = [row["evaluations"] for row in sorted(rows, key=lambda row: row["seed"])
                    if row["learner"] == learner]
            cell = _spread([seed[name] for seed in mine if name in seed], percent=True)
            deltas = [seed[name] - seed[BASELINE] for seed in mine if name in seed and BASELINE in seed]
            if suite(name) == "ood-physics" and deltas:
                cell += f" · Δ {100 * float(np.mean(deltas)):+.0f} pp"
            cells.append(cell)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def plot_comparison(summary: dict[str, dict[str, list[float]]], output: Path) -> Path:
    """Grouped bars of mean success rate per suite, with every seed as a dot."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    learners = list(summary)
    figure = Figure(figsize=(8, 4.6), dpi=150, facecolor=SURFACE)
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    width = 0.8 / max(len(learners), 1)
    labelled: set[str] = set()
    for index, learner in enumerate(learners):
        color = COLORS.get(learner, MUTED)
        for position, group in enumerate(SUITES):
            values = summary[learner][group]
            if not values:
                continue
            x = position - 0.4 + width * (index + 0.5)
            axes.bar(x, np.mean(values), width * 0.86, color=color, alpha=0.3, linewidth=0,
                     label=None if learner in labelled else learner)
            labelled.add(learner)
            axes.scatter(np.full(len(values), x), values, s=30, color=color, edgecolors=SURFACE,
                         linewidths=1.2, zorder=3)
    axes.set_xticks(range(len(SUITES)), list(SUITES.values()))
    axes.set_ylim(0, 1.02)
    axes.yaxis.set_major_formatter(PercentFormatter(1.0))
    axes.set_ylabel("Success rate (bar: mean; dots: seeds)", color=MUTED, fontsize=10)
    axes.set_facecolor(SURFACE)
    axes.grid(axis="y", color=GRID, lw=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(GRID)
    axes.tick_params(colors=MUTED, labelsize=9, length=0)
    axes.legend(frameon=False, fontsize=9, labelcolor=INK, ncols=min(len(learners), 5),
                loc="upper left", bbox_to_anchor=(0, -0.1))
    seeds = max((len(values["seeds"]) for values in summary.values()), default=0)
    axes.set_title(f"Zero-shot generalization across seeds (up to {seeds} per learner)",
                   loc="left", color=INK, fontsize=13, fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, facecolor=SURFACE, bbox_inches="tight")
    return output


def plot_levels(folders: list[Path], output: Path, levels: int | None = None) -> Path:
    """Curriculum level against transitions: one panel per learner, one line per seed.
    `folders` are progress/ (or train/) directories holding run.json and metrics;
    `levels` fixes the y range to the curriculum's size (default: highest level reached)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    runs: dict[str, list[tuple[int, dict[str, np.ndarray]]]] = {}
    for folder in folders:
        run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        learner: str = LEARNERS.get(run["algorithm"]) or run["algorithm"]
        runs.setdefault(learner, []).append((int(run["seed"]), training_curve(folder)))
    learners = [name for name in ORDER if name in runs] + sorted(set(runs) - set(ORDER))
    if not learners:
        raise ValueError("no runs to plot")
    top = levels or max(int(curve["levels"].max()) + 1 for seeds in runs.values() for _, curve in seeds
                        if len(curve["levels"]))

    figure = Figure(figsize=(2.6 * len(learners), 2.9), dpi=150, facecolor=SURFACE)
    FigureCanvasAgg(figure)
    panels = np.atleast_1d(figure.subplots(1, len(learners), sharey=True, gridspec_kw=dict(wspace=0.08)))
    for axes, learner in zip(panels, learners):
        color = COLORS.get(learner, SERIES)
        ends: dict[int, list[str]] = {}  # final level -> seeds, labelled once per level
        end = 0
        for index, (seed, curve) in enumerate(sorted(runs[learner], key=lambda item: item[0])):
            x, y = curve["steps"], curve["levels"] + 1
            if not len(x):
                continue
            # Start at level 1 from zero; offset seeds slightly so equal levels stay distinct.
            x, y = np.concatenate(([0], x)), np.concatenate(([1], y))
            axes.step(x, y + 0.06 * (index - 1), where="post", color=color, lw=1.8, alpha=0.95 - 0.25 * index)
            ends.setdefault(int(y[-1]), []).append(f"s{seed}")
            end = max(end, int(x[-1]))
        for level, seeds in ends.items():
            axes.text(end, level + 0.28, " ".join(seeds), color=color, fontsize=8, ha="right", va="center")
        axes.set_title(learner, loc="left", color=INK, fontsize=11, fontweight="bold")
        axes.set_facecolor(SURFACE)
        axes.grid(axis="y", color=GRID, lw=0.8)
        axes.set_axisbelow(True)
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axes.spines[side].set_color(GRID)
        axes.tick_params(colors=MUTED, labelsize=9, length=0)
        axes.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k" if value else "0"))
        axes.xaxis.set_major_locator(MultipleLocator(250_000))
        axes.set_xlim(left=0)
    panels[0].set_ylim(0.6, top + 0.6)
    panels[0].yaxis.set_major_locator(MultipleLocator(1))
    panels[0].set_ylabel("Curriculum level", color=MUTED, fontsize=10)
    figure.supxlabel("Environment transitions", color=MUTED, fontsize=10, y=-0.04)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, facecolor=SURFACE, bbox_inches="tight")
    return output


def compare(patterns: list[str], output: Path, jobs: Path = Path("data/jobs")) -> str:
    """Write `report.md` (by suite, then by evaluation) and `comparison.png` for the
    finished jobs matching `patterns`."""
    rows = seed_results(jobs, patterns)
    summary = aggregate(rows)
    if not summary:
        raise SystemExit(f"No finished evaluations under {jobs} match {patterns}")
    table = ("## By suite\n\n" + comparison_table(summary) + "\n## By evaluation\n\n"
             + evaluation_table(rows) + f"\nΔ: mean per-seed change from nominal `{BASELINE}`, in percentage points.\n")
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.md").write_text(table, encoding="utf-8", newline="\n")  # LF on Windows too
    plot_comparison(summary, output / "comparison.png")
    return table


def main() -> None:
    import argparse
    import tempfile
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--train", type=Path, help="Published train/ (or progress/) directory: training curve")
    source.add_argument("--compare", nargs="+", metavar="JOB_GLOB",
                        help="Job name globs under data/jobs (e.g. 'biped-*-v4-s*'): multi-seed report")
    source.add_argument("--levels", nargs="+", type=Path, metavar="DIR",
                        help="progress/ or train/ directories: curriculum level per learner and seed")
    parser.add_argument("--curriculum-size", type=int, help="With --levels: y axis up to this level")
    parser.add_argument("--nml-return-through", type=int, metavar="TRANSITIONS",
                        help="With --train: plot NML episode returns through this transition")
    parser.add_argument("--output", type=Path, required=True, help="Plot path, or report directory with --compare")
    args = parser.parse_args()
    if args.compare:
        print(compare(args.compare, args.output), end="")
        return
    # Stage beside the destination; publish only a complete image.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".plot-", dir=args.output.parent) as temporary:
        staged = Path(temporary) / args.output.name
        if args.levels:
            stage = plot_levels(args.levels, staged, args.curriculum_size)
        elif args.nml_return_through is not None:
            stage = plot_nml_return(args.train, staged, args.nml_return_through)
        else:
            stage = plot_training(args.train, staged)
        stage.replace(args.output)


if __name__ == "__main__":
    main()
