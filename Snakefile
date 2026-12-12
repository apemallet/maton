from pathlib import Path

from maton.algorithms import algorithm
from maton.jobs import Job, NAME, JOB_NAME, fingerprint, read_toml
from maton.nml_report import METHODS as NML_METHODS
from maton.plots import comparison_sources
from maton.talk import media
from maton.web import sources as web_sources


wildcard_constraints:
    job=JOB_NAME,
    evaluation=NAME,
    walker=NAME,
    pose="zero|neutral",
    preview=r"[0-9]{8}-level[1-9][0-9]*-seed[0-9]+",
    report=NAME,
    seed=r"0|[1-9][0-9]*"


JOBS = Path("configs/jobs")


def job(wildcards):
    return Job.run(JOBS, wildcards.job)


def job_config(wildcards):
    return job(wildcards).path.as_posix()


def training_signature(wildcards):
    experiment = job(wildcards)
    experiment.assert_training_identity(Path(f"data/jobs/{wildcards.job}/train"))
    return fingerprint(experiment.training_spec())


def evaluation_signature(wildcards):
    experiment = job(wildcards)
    protocols = {name: evaluation.spec() for name, evaluation in experiment.evaluations.items()}
    if face := read_toml(experiment.reference("walker")).get("face"):
        for protocol in protocols.values():
            protocol.setdefault("face", face)
    return protocols


def evaluation_directory(name):
    stage = "zero-shot" if name.startswith("zero-shot/") else "eval"
    return f"data/jobs/{name}/{stage}"


def saved_episode(wildcards):
    """Episode i of an evaluation uses seed `evaluation.seed + i`; videos are named by seed."""
    protocol = job(wildcards).evaluations[wildcards.evaluation]
    index = int(wildcards.seed) - protocol.seed
    if not 0 <= index < protocol.episodes:
        raise ValueError(f"Seed {wildcards.seed} is not one of {wildcards.evaluation}'s episodes")
    return f"{evaluation_directory(wildcards.job)}/{wildcards.evaluation}/episode-{index:04d}"


def render_input(wildcards):
    saved_episode(wildcards)  # validate before depending on the job's evaluations
    return evaluation_directory(wildcards.job)


def targets(name):
    return [path for experiment in Job.named(JOBS, name) for path in run_targets(experiment)]


def run_targets(experiment):
    name = experiment.name
    videos = [
        f"data/jobs/{name}/render/{evaluation}-seed{protocol.seed + index}.mp4"
        for evaluation, protocol in experiment.evaluations.items() for index in protocol.render
    ]
    if name.startswith("zero-shot/"):
        return [evaluation_directory(name), *videos]
    return [f"data/jobs/{name}/train", f"data/jobs/{name}/plots/training.png"] + [
        evaluation_directory(name)
    ] * bool(experiment.evaluations) + [
        f"data/jobs/{name}/curve"
    ] * (experiment.curve is not None) + videos


rule all:
    input:
        targets(config.get("job", "smoke-ppo"))


rule train:
    input:
        # The semantic signature below tracks training settings only.
        config=lambda w: ancient(job_config(w)),
        inherited=lambda w: [ancient(p.as_posix()) for p in job(w).config_paths[:-1]],
        source=lambda w: [job(w).source_train().as_posix()] if job(w).source is not None else [],
        walker=lambda w: ancient(job(w).reference("walker").as_posix()),
        curriculum=lambda w: ancient(job(w).reference("curriculum").as_posix()),
        lock="uv.lock"
    output:
        protected(directory("data/jobs/{job}/train"))
    params:
        signature=training_signature,
        seed=lambda w: job(w).seed
    threads: 1
    resources:
        mem_mb=4096,
        runtime=240,
        training_slots=1
    shell:
        "uv run python -m maton.workflow train --config {input.config:q} --seed {params.seed} --output {output:q}"


rule evaluate:
    input:
        train="data/jobs/{job}/train",
        config=lambda w: ancient(job_config(w))
    output:
        # Every named evaluation, built in one process: one startup and compile per job.
        directory("data/jobs/{job}/eval")
    params:
        protocol=evaluation_signature,
        seed=lambda w: job(w).seed
    threads: 1
    resources:
        mem_mb=2048,
        runtime=240
    shell:
        "uv run python -m maton.workflow evaluate --config {input.config:q} "
        "--seed {params.seed} --train {input.train:q} --output {output:q}"


def zero_shot_checkpoint(wildcards):
    experiment = job(wildcards)
    if experiment.source is None or experiment.source_checkpoint != "final":
        raise ValueError("Zero-shot jobs require a final checkpoint in continue_from")
    progress = Path("data/jobs") / experiment.source.name / "progress"
    weights = progress / algorithm(experiment.algorithm).final
    metadata = weights.with_suffix(".json")
    return [str(weights), str(progress / "run.json")] + (
        [str(metadata)] if weights.suffix == ".eqx" else []
    )


rule zero_shot:
    input:
        # Evaluation settings are tracked by the protocol. Render selections do not invalidate rollouts.
        configs=lambda w: [ancient(str(path)) for path in job(w).config_paths],
        weights=zero_shot_checkpoint
    output:
        directory("data/jobs/{job}/zero-shot")
    params:
        config=job_config,
        protocol=evaluation_signature,
        seed=lambda w: job(w).seed,
        progress=lambda w: str(Path(zero_shot_checkpoint(w)[0]).parent)
    threads: 1
    resources:
        mem_mb=2048,
        runtime=120
    shell:
        "uv run --no-sync python -m maton.workflow evaluate --config {params.config:q} "
        "--seed {params.seed} --train {params.progress:q} --output {output:q}"


rule curve:
    input:
        train="data/jobs/{job}/train",
        config=lambda w: ancient(job_config(w))
    output:
        # Every-level success rates at periodic snapshots (transfer and forgetting).
        directory("data/jobs/{job}/curve")
    params:
        protocol=lambda w: job(w).curve.spec(),
        seed=lambda w: job(w).seed
    threads: 1
    resources:
        mem_mb=2048,
        runtime=240
    shell:
        "uv run python -m maton.workflow curve --config {input.config:q} "
        "--seed {params.seed} --train {input.train:q} --output {output:q}"


rule render:
    input:
        episode=render_input
    output:
        ensure("data/jobs/{job}/render/{evaluation}-seed{seed}.mp4", non_empty=True)
    params:
        episode=saved_episode
    threads: 1
    resources:
        mem_mb=1024,
        runtime=30
    shell:
        "uv run python -m maton.workflow render --episode {params.episode:q} --output {output:q}"


rule archive_preview:
    input:
        "data/jobs/{job}/preview/{preview}/episode.mp4"
    output:
        ensure("data/jobs/{job}/render/preview/{preview}.mp4", non_empty=True)
    shell:
        "cp {input:q} {output:q}"


rule trace:
    input:
        episode=render_input
    output:
        ensure("data/jobs/{job}/trace/{evaluation}-seed{seed}.json", non_empty=True)
    params:
        episode=saved_episode
    threads: 1
    resources:
        mem_mb=512,
        runtime=5
    shell:
        "uv run python -m maton.workflow trace --episode {params.episode:q} --output {output:q}"


rule trace_preview:
    input:
        episode="data/jobs/{job}/preview/{preview}/rollout/episode-0000"
    output:
        ensure("data/jobs/{job}/trace/preview/{preview}.json", non_empty=True)
    threads: 1
    resources:
        mem_mb=512,
        runtime=5
    shell:
        "uv run python -m maton.workflow trace --episode {input.episode:q} --output {output:q}"


rule plot:
    input:
        train="data/jobs/{job}/train"
    output:
        ensure("data/jobs/{job}/plots/training.png", non_empty=True)
    threads: 1
    resources:
        mem_mb=1024,
        runtime=5
    shell:
        "uv run python -m maton.plots --train {input.train:q} --output {output:q}"


rule nml_training_return:
    input:
        "data/jobs/{job}/progress/metrics.jsonl"
    output:
        ensure("data/jobs/{job}/plots/training-return-{through}.pdf", non_empty=True)
    wildcard_constraints:
        job=r"advanced/biped-dreamer-NML-v[23]-s[0-9]+",
        through=r"[1-9][0-9]*"
    params:
        progress=lambda w: f"data/jobs/{w.job}/progress"
    threads: 1
    resources:
        mem_mb=1024,
        runtime=5
    shell:
        "uv run python -m maton.plots --train {params.progress:q} "
        "--nml-return-through {wildcards.through} --output {output:q}"


def report_jobs(wildcards):
    """Every seed of the report's main jobs: biped-{learner}-{report}-s{seed} (no variants)."""
    return sorted(run.name for path in JOBS.glob(f"biped-*-{wildcards.report}.toml") for run in Job.runs(path))


def comparison_inputs(wildcards):
    """Use available evaluations, including shared runs without local train/."""
    paths = []
    for name in report_jobs(wildcards):
        sources = comparison_sources(Path("data/jobs") / name)
        if sources is not None:
            run, progress, summaries = sources
            paths.extend([run, *summaries])
            if progress is not None:
                paths.append(progress)
    if not paths:
        raise ValueError(f"No evaluated runs available for report {wildcards.report!r}")
    return [path.as_posix() for path in paths]


rule report:
    input:
        comparison_inputs
    output:
        markdown=ensure("data/reports/{report}/report.md", non_empty=True),
        figure=ensure("data/reports/{report}/comparison.png", non_empty=True)
    params:
        jobs=report_jobs,
        folder=lambda w: f"data/reports/{w.report}"
    wildcard_constraints:
        report=rf"(?!nml-v1-zero-shot/){NAME}"
    threads: 1
    resources:
        mem_mb=1024,
        runtime=5
    shell:
        "uv run python -m maton.plots --compare {params.jobs:q} --output {params.folder:q}"


NML_V1_JOBS = [f"zero-shot/biped-{method}-v4-nml-v1-s0" for method in NML_METHODS]


rule nml_v1_report:
    input:
        rollouts=[evaluation_directory(name) for name in NML_V1_JOBS],
        videos=lambda w: [target for name in NML_V1_JOBS for target in targets(name)
                          if target.endswith(".mp4")]
    output:
        ensure("data/reports/nml-v1-zero-shot/report.md", non_empty=True)
    params:
        evaluations=[f"{evaluation_directory(name)}/nml-v1" for name in NML_V1_JOBS]
    threads: 1
    resources:
        mem_mb=1024,
        runtime=5
    shell:
        "uv run python -m maton.nml_report --output {output:q} "
        "--evaluations {params.evaluations:q} --videos {input.videos:q}"


def report_progress(wildcards):
    paths = [Path(f"data/jobs/{name}/progress") for name in report_jobs(wildcards)]
    return [ancient(path.as_posix()) for path in paths if (path / "run.json").is_file()]


def curriculum_size(wildcards):
    first = report_jobs(wildcards)[0]
    return len(Job.run(JOBS, first).training_spec()["curriculum"]["levels"])


rule levels:
    input:
        # Shared progress logs; a job still training contributes its metrics so far.
        progress=report_progress
    output:
        ensure("data/reports/{report}/levels.png", non_empty=True)
    params:
        size=curriculum_size
    threads: 1
    resources:
        mem_mb=1024,
        runtime=5
    shell:
        "uv run python -m maton.plots --levels {input.progress:q} --curriculum-size {params.size} --output {output:q}"


rule preview:
    input:
        walker="configs/walkers/{walker}.toml"
    output:
        ensure("data/walkers/{walker}/{pose}.png", non_empty=True)
    threads: 1
    resources:
        mem_mb=1024,
        runtime=5
    shell:
        "uv run python -m maton.workflow preview --walker {input.walker:q} "
        "--pose {wildcards.pose:q} --output {output:q}"


def level_preview_inputs(wildcards):
    path = Path("configs") / wildcards.kind / f"{wildcards.course}.toml"
    if wildcards.kind == "jobs":
        experiment = Job.named(JOBS, wildcards.course)[0]
        return dict(curriculum=experiment.reference("curriculum"), jobs=list(experiment.config_paths))
    return dict(curriculum=path)


rule preview_level:
    input:
        unpack(level_preview_inputs)
    output:
        ensure("data/{kind}/{course}/levels/level-{level}-seed{seed}.png", non_empty=True)
    wildcard_constraints:
        kind="evals|curricula|jobs",
        course=JOB_NAME,
        level=r"[1-9][0-9]*"
    threads: 1
    resources:
        mem_mb=1024,
        runtime=5
    shell:
        "uv run python -m maton.workflow preview-level --curriculum {input.curriculum:q} "
        "--level {wildcards.level:q} --seed {wildcards.seed:q} --output {output:q}"


rule web_data:
    input:
        # Rollouts already on disk, as for reports: never triggers training or evaluation.
        lambda w: [path.as_posix() for path in web_sources()]
    output:
        directory("data/web")
    threads: 1
    resources:
        mem_mb=1024,
        runtime=10
    shell:
        "uv run python -m maton.web --output {output:q}"


# `--config draft=1`: build nothing, take whatever media is on disk, placeholder the rest.
DRAFT = bool(config.get("draft"))


rule talk:
    input:
        slides="talk/slides.html",
        template="talk/template.html",
        # Every src=, data-src= or poster= "data/..." reference; Snakemake builds them first.
        media=lambda w: [] if DRAFT else media(Path("talk/slides.html"))
    params:
        draft="--draft" if DRAFT else ""
    output:
        directory("data/talk")
    threads: 1
    resources:
        mem_mb=512,
        runtime=5
    shell:
        "uv run python -m maton.talk --slides {input.slides:q} "
        "--template {input.template:q} --output {output:q} {params.draft}"
