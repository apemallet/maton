import csv
import json

import pytest

from maton.plots import (aggregate, compare, evaluation_table, plot_nml_return, plot_training, seed_results, suite,
                         training_curve)

LEVEL = {"level": 1, "name": "x", "successes": 0, "successes_required": 5, "complete": False}


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_offpolicy_windows_skip_rows_without_episodes(tmp_path):
    write_jsonl(tmp_path / "metrics.jsonl", [
        {"steps": 2048, "episode_return": None, "curriculum": LEVEL},
        {"steps": 4096, "episode_return": 3.5, "curriculum": LEVEL, "pi_loss": 0.1}])
    curve = training_curve(tmp_path)
    assert curve["steps"].tolist() == [4096] and curve["returns"].tolist() == [3.5]
    assert curve["levels"].tolist() == [1]


def test_dreamer_keeps_episode_rows_and_skips_loss_rows(tmp_path):
    write_jsonl(tmp_path / "metrics.jsonl", [
        {"step": 4, "updates": 1, "loss/dyn": 2.0},
        {"step": 512, "episode_return": 1.0, "episodes": 1, "success": False, "curriculum": LEVEL}])
    assert training_curve(tmp_path)["steps"].tolist() == [512]


def test_ppo_rows_need_completed_episodes(tmp_path):
    with (tmp_path / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ["steps", "episodes", "episode_return_mean", "curriculum_level"])
        writer.writeheader()
        writer.writerow(dict(steps=2048, episodes=0, episode_return_mean=0.0, curriculum_level=0))
        writer.writerow(dict(steps=4096, episodes=3, episode_return_mean=2.0, curriculum_level=2))
    curve = training_curve(tmp_path)
    assert curve["steps"].tolist() == [4096] and curve["levels"].tolist() == [2]


def test_plot_writes_png_and_rejects_empty_metrics(tmp_path):
    write_jsonl(tmp_path / "metrics.jsonl", [
        {"steps": 2048 * i, "episode_return": float(i), "curriculum": LEVEL} for i in range(1, 60)])
    output = plot_training(tmp_path, tmp_path / "plots" / "training.png")
    assert output.read_bytes().startswith(b"\x89PNG")
    write_jsonl(tmp_path / "metrics.jsonl", [{"steps": 2048, "episode_return": None, "curriculum": LEVEL}])
    with pytest.raises(ValueError, match="no completed episodes"):
        plot_training(tmp_path, tmp_path / "empty.png")


def test_nml_return_filters_before_smoothing_and_splits_reward_phases(tmp_path, monkeypatch):
    from matplotlib.axes import Axes

    rows = [
        {"step": step, "episode_return": value, "episode_level": level,
         "curriculum": dict(LEVEL, level=active)}
        for step, value, level, active in (
            *[(i, 10, 3, 3) for i in range(1, 250)],
            (250, 10, 3, 4),  # The episode that promotes still uses the old reward.
            *[(i, 20, 4, 4) for i in range(251, 501)],
            (501, 999, 4, 4),
        )
    ]
    write_jsonl(tmp_path / "metrics.jsonl", rows)
    scatter, means = [], []
    original_scatter, original_plot = Axes.scatter, Axes.plot

    def record_scatter(axes, x, y, **kwargs):
        scatter.extend(y)
        return original_scatter(axes, x, y, **kwargs)

    def record_plot(axes, x, y, **kwargs):
        means.extend(y)
        return original_plot(axes, x, y, **kwargs)

    monkeypatch.setattr(Axes, "scatter", record_scatter)
    monkeypatch.setattr(Axes, "plot", record_plot)
    result = plot_nml_return(tmp_path, tmp_path / "return.pdf", through=500)
    assert result.read_bytes().startswith(b"%PDF")
    assert len(scatter) == 500 and max(scatter) == 20
    assert means == pytest.approx([10, 20])


def test_curve_heatmap(tmp_path):
    from maton.plots import plot_curve
    curve = dict(job='x', levels=['flat', 'blocks'], settings=dict(every=1, episodes=10, seed=0),
                 checkpoints=[dict(steps=1000, success_rate=[0.5, 0.0]), dict(steps=2000, success_rate=[1.0, 0.3])])
    assert plot_curve(curve, tmp_path / 'curve.png').stat().st_size > 0


def fake_job(jobs, name, algorithm, seed, hours, rates):
    folder = jobs / name
    (folder / "train").mkdir(parents=True)
    (folder / "train/run.json").write_text(json.dumps({"algorithm": algorithm, "seed": seed}))
    (folder / "train/progress.json").write_text(json.dumps({"hours": hours}))
    for evaluation, rate in rates.items():
        (folder / "eval" / evaluation).mkdir(parents=True)
        (folder / "eval" / evaluation / "summary.json").write_text(json.dumps({"success_rate": rate}))


def test_multi_seed_report_groups_learners_suites_and_skips_unfinished_jobs(tmp_path):
    jobs = tmp_path / "jobs"
    fake_job(jobs, "biped-tdmpc2-v4-s0", "tdmpc2", 0, 2.0,
             {"level-1": 1.0, "level-2": 0.5, "ood-low-gravity": 0.25, "ood-nml-wide": 0.0,
              "nompc-level-1": 0.5, "nompc-ood-nml-wide": 0.1})
    fake_job(jobs, "biped-tdmpc2-v4-s1", "tdmpc2", 1, 4.0, {"level-1": 0.5, "ood-low-gravity": 0.75})
    fake_job(jobs, "biped-ppo-v4-s0", "ppo", 0, 0.5, {"level-7": 0.2, "curriculum-01050000": 1.0})
    (jobs / "biped-sac-v4-s0/train").mkdir(parents=True)  # still training: no eval/ yet
    (jobs / "biped-tdmpc2-v4-s1/train").rename(jobs / "biped-tdmpc2-v4-s1/progress")  # shared, not built here
    assert [suite(name) for name in ("level-3", "ood-heavy-weak", "ood-nml-medium", "hard-final")] == [
        "id", "ood-physics", "ood-nml", None]
    rows = seed_results(jobs, ["biped-*-v4-s*"])
    summary = aggregate(rows)
    assert list(summary) == ["TD-MPC2", "TD-MPC2 (no MPC)", "PPO"]
    assert summary["TD-MPC2"]["id"] == [0.75, 0.5] and summary["TD-MPC2"]["ood-physics"] == [0.25, 0.75]
    assert summary["TD-MPC2"]["ood-nml"] == [0.0] and summary["TD-MPC2"]["hours"] == [2.0, 4.0]
    assert summary["TD-MPC2 (no MPC)"] == {"id": [0.5], "ood-physics": [], "ood-nml": [0.1],
                                            "hours": [2.0], "seeds": [0]}
    assert summary["PPO"]["id"] == [0.2]  # non-suite evaluations are ignored
    by_evaluation = evaluation_table(rows).splitlines()
    assert by_evaluation[0] == "| Evaluation | TD-MPC2 | TD-MPC2 (no MPC) | PPO |"
    assert [line.split(" | ")[0] for line in by_evaluation[2:]] == [
        "| level-1", "| level-2", "| level-7", "| ood-low-gravity", "| ood-nml-wide"]
    # s0 drops 50% -> 25% from nominal level-2; s1 has no level-2, so it adds no change.
    assert "| ood-low-gravity | 50% (25%–75%) · Δ -25 pp | – | – |" in by_evaluation
    assert "| ood-nml-wide | 0% | 10% | – |" in by_evaluation  # different course: no Δ
    table = compare(["biped-*-v4-s*"], tmp_path / "report", jobs)
    lines = table.splitlines()
    assert lines[0] == "## By suite" and lines[2].startswith("| Learner | Seeds |")
    assert lines[2 + 2 + 3 + 1] == "## By evaluation"
    assert "| TD-MPC2 | s0, s1 | 62% (50%–75%) | 50% (25%–75%) | 0% | 3.00 (2.00–4.00) |" in table
    assert "| TD-MPC2 (no MPC) | s0 | 50% | – | 10% | same run |" in table
    assert (tmp_path / "report/report.md").read_text() == table
    assert (tmp_path / "report/comparison.png").stat().st_size > 0
    with pytest.raises(SystemExit):
        compare(["biped-*-v9-s*"], tmp_path / "empty", jobs)


def test_levels_plot_one_panel_per_learner(tmp_path):
    from maton.plots import plot_levels
    folders = []
    for algorithm, seed in (("sac", 0), ("sac", 1), ("ppo", 0)):
        folder = tmp_path / f"{algorithm}-s{seed}"
        folder.mkdir()
        (folder / "run.json").write_text(json.dumps({"algorithm": algorithm, "seed": seed}))
        write_jsonl(folder / "metrics.jsonl", [
            {"steps": 1000 * i, "episode_return": 1.0, "curriculum": dict(LEVEL, level=i // 3)} for i in range(1, 10)])
        folders.append(folder)
    assert plot_levels(folders, tmp_path / "levels.png", levels=7).read_bytes().startswith(b"\x89PNG")
    with pytest.raises(ValueError, match="no runs"):
        plot_levels([], tmp_path / "empty.png")


def test_continual_windows_plot_speed_by_regime(tmp_path, monkeypatch):
    from matplotlib.axes import Axes

    write_jsonl(tmp_path / "metrics.jsonl", [{"step": 8, "updates": 1}] + [
        {"step": 2048 * i, "window_return": float(i), "mean_speed": i / 100, "regime": i // 20,
         "regime_name": "x", "curriculum": LEVEL} for i in range(60)])
    curve = training_curve(tmp_path)
    assert curve["speeds"][-1] == pytest.approx(0.59) and curve["levels"].tolist()[::20] == [0, 1, 2]
    markers, labels = [], []
    axvline, set_ylabel = Axes.axvline, Axes.set_ylabel
    monkeypatch.setattr(Axes, "axvline", lambda self, x, *a, **k: markers.append(x) or axvline(self, x, *a, **k))
    monkeypatch.setattr(Axes, "set_ylabel",
                        lambda self, text, *a, **k: labels.append(text) or set_ylabel(self, text, *a, **k))
    assert plot_training(tmp_path, tmp_path / "training.png").read_bytes().startswith(b"\x89PNG")
    assert sorted(set(markers)) == [2048 * 20, 2048 * 40]
    assert labels == ["Forward speed (m/s)", "Regime"]
