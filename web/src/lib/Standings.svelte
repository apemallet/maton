<script lang="ts">
  import { flip } from 'svelte/animate';
  import { ALGORITHMS, duration, sample } from './replay';
  import type { Course, CourseReplay, Run, Trace } from './types';

  let { course, entries, time }: {
    course: Course;
    entries: { run: Run; replay: CourseReplay; trace?: Trace }[];
    time: number;
  } = $props();

  // Live order: whoever has finished (fastest first), then whoever is furthest along.
  const ranked = $derived(
    entries
      .map((entry) => {
        const { trace, replay } = entry;
        const done = !!trace && time >= duration(trace);
        const x = trace ? Math.max(0, sample(trace, time)[0]) : 0;
        const finished = done && replay.success;
        return { ...entry, done, finished, x, progress: finished ? 1 : Math.min(1, x / course.finish) };
      })
      .sort((a, b) =>
        a.finished || b.finished
          ? Number(b.finished) - Number(a.finished) || a.replay.seconds - b.replay.seconds
          : Math.round(b.x * 10) - Math.round(a.x * 10) || a.run.id.localeCompare(b.run.id)
      )
  );
  // The list the animation watches changes only when the order does, not on every frame.
  const order = $derived(ranked.map((row) => row.run.id).join('\n'));
  const ids = $derived(order.split('\n'));
  const rows = $derived(new Map(ranked.map((row) => [row.run.id, row])));
</script>

<ol class="slab divide-y divide-rule">
  {#each ids as id, place (id)}
    {@const row = rows.get(id)!}
    <li animate:flip={{ duration: 450 }} class="grid grid-cols-[2rem_1fr_5.5rem] items-center gap-3 bg-panel px-3 py-2 sm:grid-cols-[2rem_13rem_1fr_5.5rem]">
      <span class="font-head text-xl font-extrabold {place === 0 ? 'text-accent' : 'text-muted'}">{place + 1}</span>
      <span class="flex min-w-0 items-center gap-2">
        <span class="swatch" style:background="var(--{row.run.algorithm})"></span>
        <span class="min-w-0">
          <span class="block font-head text-sm font-bold">{ALGORITHMS[row.run.algorithm] ?? row.run.algorithm}</span>
          <span class="block truncate font-mono text-[0.65rem] text-muted">{row.run.id}</span>
        </span>
      </span>
      <span class="relative col-span-2 col-start-2 row-start-2 h-3 border border-line bg-bg-2 sm:col-span-1 sm:col-start-3 sm:row-start-1">
        <span class="absolute inset-y-0 left-0" style:width="{row.progress * 100}%" style:background="var(--{row.run.algorithm})"></span>
        <span class="absolute -top-1 h-4.5 w-1.5 -translate-x-1/2 bg-line" style:left="{row.progress * 100}%"></span>
      </span>
      <span class="col-start-3 row-start-1 text-right font-mono text-sm tabular-nums sm:col-start-4
        {row.finished ? 'font-semibold text-good' : row.done ? 'text-bad' : ''}">
        {#if row.finished}✓ {row.replay.seconds.toFixed(1)} s{:else if row.done}✗ {row.replay.distance.toFixed(1)} m{:else}{row.x.toFixed(1)} m{/if}
      </span>
    </li>
  {/each}
</ol>
