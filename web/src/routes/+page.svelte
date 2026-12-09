<script lang="ts">
  import { replaceState } from '$app/navigation';
  import { onMount, tick } from 'svelte';
  import { fade, fly } from 'svelte/transition';
  import { onscreen, reducedMotion, reveal } from '#lib/actions.ts';
  import { load, loadTrace } from '#lib/api.ts';
  import Controls from '#lib/Controls.svelte';
  import CoursePicker from '#lib/CoursePicker.svelte';
  import Hero from '#lib/Hero.svelte';
  import Lane from '#lib/Lane.svelte';
  import { ALGORITHMS, courseName, courseRuns, courseTag, defaultCourse, defaultRuns, duration } from '#lib/replay.ts';
  import Scoreboard from '#lib/Scoreboard.svelte';
  import Standings from '#lib/Standings.svelte';
  import Strata from '#lib/Strata.svelte';
  import type { Course, Index, Trace } from '#lib/types.ts';

  const REPO = 'https://github.com/apemallet/maton';
  const HOLD = 2.5; // seconds on the last frame before the race restarts

  let index = $state.raw<Index | null>(null);
  let error = $state('');
  let courseId = $state('');
  let selected = $state<string[]>([]);
  let traces = $state<Record<string, Trace>>({});
  let time = $state(0);
  let playing = $state(true);
  let speed = $state(1);
  let lidar = $state(true);
  let trails = $state(false);
  let theme = $state('light');
  let racing = $state(false); // the race is on screen

  const course = $derived(index?.courses.find((c) => c.id === courseId));
  const runs = $derived(course && index ? courseRuns(course, index.runs) : []);
  const entries = $derived(
    runs
      .filter((run) => selected.includes(run.id))
      .map((run) => {
        const replay = course!.replays.find((r) => r.run === run.id)!;
        return { run, replay, trace: traces[replay.file] };
      })
  );
  const length = $derived(Math.max(0, ...entries.map((e) => (e.trace ? duration(e.trace) : 0))));

  $effect(() => {
    for (const { replay, trace } of entries) {
      if (trace) continue;
      loadTrace(replay.file)
        .then((t) => (traces[replay.file] = t))
        .catch((e) => (error = e.message));
    }
  });

  function openCourse(next: Course, wanted: string[] = selected) {
    courseId = next.id;
    const kept = wanted.filter((id) => next.replays.some((r) => r.run === id));
    selected = kept.length ? kept : defaultRuns(next, index!.runs);
    time = 0;
    playing = !reducedMotion();
  }

  // The address bar links to what is on screen.
  function remember() {
    replaceState(`?${new URLSearchParams({ course: courseId, runs: selected.join(',') })}`, {});
  }

  function pick(next: Course) {
    openCourse(next);
    remember();
  }

  async function watch(next: Course, run: string) {
    openCourse(next, [run]);
    remember();
    await tick();
    document.getElementById('lanes')?.scrollIntoView({ block: 'start' });
  }

  function toggle(id: string) {
    selected = selected.includes(id) ? selected.filter((s) => s !== id) : [...selected, id];
    remember();
  }

  function toggleTheme() {
    theme = theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem('theme', theme);
    } catch {
      // private browsing: the choice just isn't remembered
    }
  }

  function seek(to: number) {
    playing = false;
    time = Math.max(0, Math.min(length, to));
  }

  function keys(event: KeyboardEvent) {
    if (!racing || (event.target as HTMLElement).closest('input, button, a')) return;
    if (event.key === ' ') playing = !playing;
    else if (event.key === 'ArrowLeft') seek(time - 0.2);
    else if (event.key === 'ArrowRight') seek(time + 0.2);
    else return;
    event.preventDefault();
  }

  onMount(() => {
    theme = document.documentElement.dataset.theme ?? 'light';
    load<Index>('index.json')
      .then(async (data) => {
        index = data;
        const query = new URLSearchParams(location.search);
        const linked = data.courses.find((c) => c.id === query.get('course'));
        openCourse(linked ?? defaultCourse(data.courses, data.runs), query.get('runs')?.split(',') ?? []);
        if (location.hash) {
          await tick();
          document.querySelector(location.hash)?.scrollIntoView();
        }
      })
      .catch((e) => (error = e.message));

    let last = performance.now();
    let frame = requestAnimationFrame(function step(now) {
      const elapsed = Math.min(0.1, (now - last) / 1000);
      last = now;
      if (playing && racing && length) {
        const next = time + elapsed * speed;
        time = next > length + HOLD ? 0 : next;
      }
      frame = requestAnimationFrame(step);
    });
    return () => cancelAnimationFrame(frame);
  });
</script>

<svelte:window onkeydown={keys} />

<nav class="fixed inset-x-0 top-0 z-30 border-b border-rule bg-bg/75 backdrop-blur-md">
  <div class="mx-auto flex max-w-6xl items-center gap-5 px-5 py-3">
    <a href="#top" class="flex items-center gap-2 font-head text-lg font-extrabold tracking-tight">
      <img src="/favicon.svg" alt="" class="size-6" />
      bottwalker
    </a>
    <div class="ml-auto flex items-center gap-5 font-mono text-xs tracking-[0.12em] uppercase">
      <a class="hidden hover:text-accent sm:block" href="#race">Race</a>
      <a class="hidden hover:text-accent sm:block" href="#scores">Scores</a>
      <a class="hover:text-accent" href={REPO}>GitHub</a>
      <button class="button !px-2.5 !py-1.5" aria-label="Switch to {theme === 'dark' ? 'light' : 'dark'} theme" onclick={toggleTheme}>
        {theme === 'dark' ? '☀' : '☾'}
      </button>
    </div>
  </div>
</nav>

<div id="top"></div>

{#if error}
  <p class="slab fixed top-20 left-1/2 z-40 -translate-x-1/2 !border-bad px-4 py-3 text-bad" role="alert">{error}</p>
{/if}

{#if !index || !course}
  <p class="grid h-screen animate-pulse place-items-center font-mono text-muted">{error ? '' : 'lacing up…'}</p>
{:else}
  <main>
    <Hero {index} {theme} />
    <Strata />

    <section id="race" class="mx-auto max-w-6xl scroll-mt-16 px-5 pt-14 pb-20" use:onscreen={(v) => (racing = v)}>
      <div use:reveal>
        <p class="kicker">The race</p>
        <h2 class="mt-3 mb-8 max-w-2xl text-3xl font-bold tracking-tight sm:text-4xl">
          Same course. Same physics. May the best brain win.
        </h2>
      </div>

      <div use:reveal={80}>
        <CoursePicker {index} active={course} onpick={pick} />
      </div>

      <div id="lanes" class="mt-10 scroll-mt-20" use:reveal>
        {#key courseId}
          <div in:fly={{ y: 16, duration: 450 }} class="flex flex-wrap items-baseline gap-x-4">
            <h3 class="text-2xl font-extrabold tracking-tight">{courseName(course)}</h3>
            <p class="font-mono text-xs text-muted">
              {courseTag(course)} · {course.finish.toFixed(0)} m
              {#each Object.entries(course.physics) as [name, scale] (name)} · {name} ×{scale}{/each}
            </p>
          </div>
        {/key}

        <div class="mt-4 flex flex-wrap gap-2" role="group" aria-label="Runs on this course">
          {#each runs as run (run.id)}
            {@const on = selected.includes(run.id)}
            <button
              class="flex items-center gap-2 border border-line px-3 py-1.5 font-mono text-xs transition-all duration-200
                {on ? 'bg-panel shadow-[3px_3px_0_var(--rule)]' : 'border-dashed opacity-55 hover:opacity-100'}"
              aria-pressed={on}
              onclick={() => toggle(run.id)}
            >
              <span class="swatch" style:background={on ? `var(--${run.algorithm})` : 'transparent'}></span>
              <span class="font-semibold">{ALGORITHMS[run.algorithm] ?? run.algorithm}</span>
              <span class="text-muted">{run.id}</span>
            </button>
          {/each}
        </div>

        {#if entries.length}
          <div class="mt-6">
            <Standings {course} {entries} {time} />
          </div>
          <div class="mt-6 grid gap-6">
            {#each entries as { run, replay, trace } (`${courseId}/${run.id}`)}
              <div in:fly={{ y: 24, duration: 450 }} out:fade={{ duration: 0 }}>
                <Lane {course} {run} {replay} {trace} {time} {lidar} {trails} {theme} />
              </div>
            {/each}
          </div>
        {:else}
          <p class="mt-6 border border-dashed border-line p-10 text-center text-muted">Pick a runner above.</p>
        {/if}
      </div>
    </section>

    <Strata />
    <section id="scores" class="mx-auto max-w-6xl scroll-mt-16 px-5 pt-14 pb-24">
      <div use:reveal>
        <p class="kicker">Report card</p>
        <h2 class="mt-3 mb-2 text-3xl font-bold tracking-tight sm:text-4xl">Who actually makes it across?</h2>
        <p class="mb-8 max-w-xl text-muted">Share of tries that reached the flag. Click any square to watch one.</p>
      </div>
      <Scoreboard {index} onpick={watch} />
    </section>
  </main>

  <footer class="border-t-2 border-line bg-bg-2">
    <div class="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-5 py-10 text-sm text-muted">
      <p>No videos were harmed: each replay is a few dozen kilobytes of joint positions.</p>
      <a class="button" href={REPO}>Read the code</a>
    </div>
    <div class="h-20"></div>
  </footer>

  <Controls visible={racing} bind:playing bind:speed bind:lidar bind:trails {time} {length} onseek={seek} />
{/if}
