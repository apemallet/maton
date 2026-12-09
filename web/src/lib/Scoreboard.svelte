<script lang="ts">
  import { reveal } from './actions';
  import { ALGORITHMS, courseName, scoreboard } from './replay';
  import type { Course, Index } from './types';

  let { index, onpick }: { index: Index; onpick: (course: Course, run: string) => void } = $props();

  const board = $derived(scoreboard(index));
</script>

<div class="slab overflow-x-auto p-3" use:reveal>
  <table class="w-full border-separate border-spacing-1 text-sm">
    <thead>
      <tr>
        <th class="text-left font-mono text-xs font-normal text-muted">Success rate</th>
        {#each board.courses as course (course.id)}
          <th class="min-w-20 px-1 pb-1 align-bottom font-mono text-[0.7rem] leading-tight font-normal text-muted">
            {courseName(course)}
          </th>
        {/each}
      </tr>
    </thead>
    <tbody>
      {#each board.runs as run, row (run.id)}
        <tr>
          <th class="pr-3 text-left whitespace-nowrap">
            <span class="flex items-center gap-2">
              <span class="swatch" style:background="var(--{run.algorithm})"></span>
              <span>
                <span class="block font-head text-sm font-bold">{ALGORITHMS[run.algorithm] ?? run.algorithm}</span>
                <span class="block font-mono text-[0.65rem] font-normal text-muted">{run.id}</span>
              </span>
            </span>
          </th>
          {#each board.courses as course, column (course.id)}
            {@const score = run.evaluations[course.evaluation]}
            <td class="p-0">
              {#if course.replays.some((r) => r.run === run.id) && score?.successRate != null}
                {@const rate = score.successRate}
                <button
                  class="rise h-11 w-full border border-line font-mono font-semibold tabular-nums transition-transform hover:z-10 hover:scale-110"
                  style="--i: {(row + column) * 0.25}"
                  style:background="color-mix(in oklab, var(--heat) {rate * 100}%, var(--panel))"
                  style:color={rate > 0.65 ? 'var(--bg)' : 'var(--text)'}
                  title="{run.id} on {courseName(course)}: {Math.round(rate * 100)}% of {score.episodes} tries. Click to watch."
                  onclick={() => onpick(course, run.id)}
                >
                  {Math.round(rate * 100)}%
                </button>
              {:else}
                <span class="block text-center text-muted">·</span>
              {/if}
            </td>
          {/each}
        </tr>
      {/each}
    </tbody>
  </table>
</div>
