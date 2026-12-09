from pathlib import Path

from maton.jobs import Job, NAME, JOB_NAME, fingerprint
from maton.plots import comparison_sources
from maton.talk import media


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
    return {name: evaluation.spec() for name, evaluation in job(wildcards).evaluations.items()}


def saved_episode(wildcards):
    """Episode i of an evaluation uses seed `evaluation.seed + i`; videos are named by seed."""
    protocol = job(wildcards).evaluations[wildcards.evaluation]
    index = int(wildcards.seed) - protocol.seed
    if not 0 <= index < protocol.episodes:
        raise ValueError(f"Seed {wildcards.seed} is not one of {wildcards.evaluation}'s episodes")
    return f"data/jobs/{wildcards.job}/eval/{wildcards.evaluation}/episode-{index:04d}"


def render_input(wildcards):
    saved_episode(wildcards)  # validate before depending on the job's evaluations
    return f"data/jobs/{wildcards.job}/eval"


def targets(name):
    return [path for experiment in Job.named(JOBS, name) for path in run_targets(experiment)]


def run_targets(experiment):
    name = experiment.name
    return [f"data/jobs/{name}/train", f"data/jobs/{name}/plots/training.png"] + [
        f"data/jobs/{name}/eval"
    ] * bool(experiment.evaluations) + [
        f"data/jobs/{name}/curve"
    ] * (experiment.curve is not None) + [
        f"data/jobs/{name}/render/{evaluation}-seed{protocol.seed + index}.mp4"
        for evaluation, protocol in experiment.evaluations.items() for index in protocol.render
    ]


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
    threads: 1
    resources:
        mem_mb=1024,
        runtime=5
    shell:
        "uv run python -m maton.plots --compare {params.jobs:q} --output {params.folder:q}"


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
