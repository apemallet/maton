<script lang="ts">
  let {
    visible,
    playing = $bindable(),
    speed = $bindable(),
    lidar = $bindable(),
    trails = $bindable(),
    time,
    length,
    onseek
  }: {
    visible: boolean;
    playing: boolean;
    speed: number;
    lidar: boolean;
    trails: boolean;
    time: number;
    length: number;
    onseek: (to: number) => void;
  } = $props();

  const SPEEDS = [0.25, 0.5, 1, 2];
</script>

<div
  class="fixed inset-x-0 bottom-3 z-40 px-3 transition-all duration-500 ease-deck
    {visible ? 'translate-y-0 opacity-100' : 'pointer-events-none invisible translate-y-24 opacity-0'}"
>
  <div class="slab mx-auto flex max-w-3xl flex-wrap items-center gap-x-4 gap-y-2 px-3 py-2.5">
    <button class="button primary !size-10 !p-0" aria-label={playing ? 'Pause' : 'Play'} onclick={() => (playing = !playing)}>
      <svg viewBox="0 0 16 16" class="size-4 fill-current" aria-hidden="true">
        {#if playing}<path d="M3 2h4v12H3zM9 2h4v12H9z" />{:else}<path d="M3 2l11 6-11 6z" />{/if}
      </svg>
    </button>
    <input
      class="min-w-32 flex-1 accent-accent"
      type="range"
      min="0"
      max={length}
      step="0.01"
      value={Math.min(time, length)}
      oninput={(e) => onseek(+e.currentTarget.value)}
      aria-label="Time in seconds"
    />
    <span class="w-24 text-right font-mono text-xs tabular-nums">
      {Math.min(time, length).toFixed(1)} / {length.toFixed(1)} s
    </span>
    <span class="flex border border-line font-mono text-xs" role="group" aria-label="Playback speed">
      {#each SPEEDS as s (s)}
        <button class="px-2 py-1 transition-colors {speed === s ? 'bg-ink text-bg' : ''}" aria-pressed={speed === s} onclick={() => (speed = s)}>
          {s}×
        </button>
      {/each}
    </span>
    <span class="flex gap-1 font-mono text-xs">
      <button class="border border-line px-2 py-1 transition-colors {lidar ? 'bg-ink text-bg' : ''}" aria-pressed={lidar} onclick={() => (lidar = !lidar)}>
        Lidar
      </button>
      <button class="border border-line px-2 py-1 transition-colors {trails ? 'bg-ink text-bg' : ''}" aria-pressed={trails} onclick={() => (trails = !trails)}>
        Trails
      </button>
    </span>
  </div>
</div>
