<script lang="ts">
  import { onMount } from 'svelte';
  import { cubicOut } from 'svelte/easing';
  import { Tween } from 'svelte/motion';
  import { onscreen, reducedMotion } from './actions';
  import { loadTrace } from './api';
  import { ALGORITHMS, courseName, duration, highlights } from './replay';
  import Stage from './Stage.svelte';
  import type { Index, Trace } from './types';

  let { index, theme }: { index: Index; theme: string } = $props();

  const reel = $derived(highlights(index));
  let current = $state(0);
  let trace = $state.raw<Trace | null>(null);
  let time = $state(0);
  let clock = $state(0);
  let visible = $state(true);
  let width = $state(1200);

  const item = $derived(reel[current]);
  const wide = $derived(width >= 900);
  const length = $derived(trace ? duration(trace) : 0);
  const fade = $derived(Math.max(0, Math.min(1, time / 0.6, (length + 2 - time) / 0.5)));

  const counts = new Tween([0, 0, 0], { duration: 1600, easing: cubicOut, delay: 500 });
  $effect(() => {
    counts.target = [index.courses.reduce((n, c) => n + c.replays.length, 0), index.courses.length, index.runs.length];
  });

  async function show(next: number) {
    const loaded = await loadTrace(reel[next].replay.file);
    current = next;
    trace = loaded;
    time = 0;
  }

  onMount(() => {
    const still = reducedMotion();
    show(0).then(() => still && (time = length * 0.5));
    let last = performance.now();
    let loading = false;
    let frame = requestAnimationFrame(function tick(now) {
      const elapsed = Math.min(0.1, (now - last) / 1000);
      last = now;
      if (visible && !still && trace) {
        time += elapsed;
        clock += elapsed;
        if (time > length + 2 && !loading) {
          loading = true;
          show((current + 1) % reel.length).finally(() => (loading = false));
        }
      }
      frame = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(frame);
  });
</script>

<section class="relative h-[min(92svh,780px)] min-h-[600px] overflow-hidden border-b-2 border-line" bind:clientWidth={width} use:onscreen={(v) => (visible = v)}>
  {#if trace && item}
    <div class="absolute inset-0" style:opacity={0.15 + 0.85 * fade}>
      <Stage
        class="h-full"
        {trace}
        {time}
        {clock}
        {theme}
        finish={item.course.finish}
        success={item.replay.success}
        lidar={true}
        trails={true}
        anchor={wide ? 0.68 : 0.5}
        baseline={wide ? 0.74 : 0.83}
        metres={wide ? 3.5 : 5}
        label="{ALGORITHMS[item.run.algorithm]} crossing {courseName(item.course)}"
      />
    </div>
  {/if}
  <div class="pointer-events-none absolute inset-0 bg-linear-to-b from-bg/70 to-transparent to-60% md:bg-linear-to-r md:from-bg/85 md:via-bg/35 md:to-60%"></div>

  <div class="pointer-events-none relative mx-auto max-w-6xl px-5 pt-24 md:pt-36">
    <p class="kicker rise">Reinforcement learning, live</p>
    <h1 class="rise mt-4 text-5xl leading-[0.98] font-extrabold tracking-tight sm:text-7xl lg:text-[5.5rem]" style="--i: 1">
      Watch them<br /><span class="text-accent">learn to walk.</span>
    </h1>
    <p class="rise mt-6 max-w-md text-base leading-relaxed text-muted sm:text-lg" style="--i: 2">
      Four learners, one stubborn little biped, and a lot of broken ground. Every step is real physics,
      drawn in your browser.
    </p>
    <div class="rise pointer-events-auto mt-7 flex flex-wrap gap-3" style="--i: 3">
      <a class="button primary" href="#race">Start a race <span style="animation: bob 1.4s infinite">↓</span></a>
      <a class="button" href="#scores">Who wins?</a>
    </div>
    <dl class="rise mt-9 hidden gap-9 sm:flex" style="--i: 4">
      {#each ['replays', 'courses', 'trained runs'] as name, i (name)}
        <div class="flex flex-col-reverse">
          <dt class="font-mono text-xs tracking-[0.14em] text-muted uppercase">{name}</dt>
          <dd class="font-head text-4xl font-extrabold tabular-nums">{Math.round(counts.current[i])}</dd>
        </div>
      {/each}
    </dl>
  </div>

  {#if item}
    <a
      class="slab rise absolute right-4 bottom-4 w-64 px-4 py-3 transition-transform hover:-translate-y-1"
      style="--i: 5"
      href="?course={item.course.id}&runs={item.run.id}#race"
      data-sveltekit-reload
    >
      <p class="font-mono text-[0.65rem] tracking-[0.14em] text-muted uppercase">Now walking</p>
      <p class="mt-1 flex items-center gap-2 font-head text-sm font-bold">
        <span class="swatch" style:background="var(--{item.run.algorithm})"></span>
        {ALGORITHMS[item.run.algorithm]} · {courseName(item.course)}
      </p>
      <div class="mt-2 h-1 bg-rule">
        <div class="h-full bg-accent" style:width="{length ? Math.min(100, (time / length) * 100) : 0}%"></div>
      </div>
    </a>
  {/if}
</section>
