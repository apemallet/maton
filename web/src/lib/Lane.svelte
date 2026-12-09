<script lang="ts">
  import { ALGORITHMS, courseName, duration } from './replay';
  import Stage from './Stage.svelte';
  import type { Course, CourseReplay, Run, Trace } from './types';

  let { course, run, replay, trace, time, lidar, trails, theme }: {
    course: Course;
    run: Run;
    replay: CourseReplay;
    trace?: Trace;
    time: number;
    lidar: boolean;
    trails: boolean;
    theme: string;
  } = $props();

  const done = $derived(!!trace && time >= duration(trace));
  const score = $derived(run.evaluations[course.evaluation]);
  const verdict = $derived(
    replay.success ? `Finished · ${replay.seconds.toFixed(1)} s` : `Stopped · ${replay.distance.toFixed(1)} m`
  );
</script>

<figure class="slab overflow-hidden">
  <figcaption class="flex flex-wrap items-center gap-x-3 gap-y-1 border-b border-line px-4 py-2.5">
    <span class="swatch" style:background="var(--{run.algorithm})"></span>
    <span class="font-head font-bold">{ALGORITHMS[run.algorithm] ?? run.algorithm}</span>
    <span class="font-mono text-xs text-muted">{run.id}</span>
    <span class="ml-auto font-mono text-xs text-muted">
      {#if run.steps}{(run.steps / 1e6).toFixed(2)}M steps{/if}
      {#if score?.successRate != null}
        · finishes {Math.round(score.successRate * 100)}% of {score.episodes} tries
      {/if}
    </span>
  </figcaption>
  <div class="relative h-52 sm:h-64">
    {#if trace}
      <Stage
        class="h-full"
        {trace}
        {time}
        clock={time}
        {theme}
        {lidar}
        {trails}
        finish={course.finish}
        success={replay.success}
        label="{run.id} on {courseName(course)}: {verdict}"
      />
    {:else}
      <p class="grid h-full animate-pulse place-items-center font-mono text-sm text-muted">loading…</p>
    {/if}
    {#if done}
      <span
        class="absolute top-4 right-4 border-[3px] bg-panel/90 px-3 py-1 font-head text-sm font-extrabold tracking-wide uppercase
          {replay.success ? 'border-good text-good' : 'border-bad text-bad'}"
        style="animation: stamp 0.45s var(--ease-deck) both"
      >
        {verdict}
      </span>
    {/if}
  </div>
</figure>
