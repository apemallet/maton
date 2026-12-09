<script lang="ts">
  import { CATEGORIES, category, courseName, courseRuns, courseTag, type Category } from './replay';
  import Silhouette from './Silhouette.svelte';
  import type { Course, Index } from './types';

  let { index, active, onpick }: { index: Index; active: Course; onpick: (course: Course) => void } = $props();

  // Follows the active course, until a tab is clicked.
  let tab = $derived<Category>(category(active));
  let scroller = $state<HTMLElement>();
  const cards = $derived(index.courses.filter((c) => category(c) === tab));

  // Bring the active card into view without moving the page.
  $effect(() => {
    const card = scroller?.querySelector<HTMLElement>(`[data-id="${active.id}"]`);
    if (card) scroller!.scrollTo({ left: card.offsetLeft - scroller!.clientWidth / 2 + card.clientWidth / 2, behavior: 'smooth' });
    else if (cards.length) scroller?.scrollTo({ left: 0 });
  });

  const slide = (direction: number) => scroller?.scrollBy({ left: direction * scroller.clientWidth * 0.8, behavior: 'smooth' });
</script>

<div class="flex flex-wrap items-center gap-2">
  {#each Object.entries(CATEGORIES) as [key, name] (key)}
    <button class="button {tab === key ? 'primary' : ''}" aria-pressed={tab === key} onclick={() => (tab = key as Category)}>
      {name}
    </button>
  {/each}
  <div class="ml-auto hidden gap-2 sm:flex">
    <button class="button" aria-label="Scroll courses left" onclick={() => slide(-1)}>←</button>
    <button class="button" aria-label="Scroll courses right" onclick={() => slide(1)}>→</button>
  </div>
</div>

<div class="relative -mx-5 mt-2 flex snap-x gap-4 overflow-x-auto px-5 pt-3 pb-4 [scrollbar-width:thin]" bind:this={scroller}>
  {#key tab}
    {#each cards as course, i (course.id)}
      {@const wins = course.replays.filter((r) => r.success).length}
      <button
        data-id={course.id}
        class="slab rise flex w-60 flex-none snap-start flex-col items-stretch overflow-hidden text-left transition-[transform,box-shadow,border-color] duration-200 hover:-translate-y-1
          {course.id === active.id ? '-translate-y-1 !border-accent !shadow-[5px_5px_0_var(--accent)]' : ''}"
        style="--i: {Math.min(i, 8) * 0.5}"
        aria-pressed={course.id === active.id}
        onclick={() => onpick(course)}
      >
        <Silhouette {course} class="h-20 w-full flex-none border-b border-line bg-bg-2" />
        <span class="block px-3 pt-2 font-head font-bold">{courseName(course)}</span>
        <span class="block px-3 font-mono text-[0.7rem] text-muted">{courseTag(course)}</span>
        <span class="mt-auto flex items-center gap-1 px-3 py-2 font-mono text-[0.7rem]">
          {#each courseRuns(course, index.runs) as run (run.id)}
            <span class="swatch" style:background="var(--{run.algorithm})" title={run.id}></span>
          {/each}
          <span class="ml-auto {wins ? 'text-good' : 'text-bad'}">{wins}/{course.replays.length} finish</span>
        </span>
      </button>
    {/each}
  {/key}
</div>
