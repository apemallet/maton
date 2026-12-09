<script lang="ts">
  import { drawScene, readPalette, type Scene } from './draw';

  type Props = Omit<Scene, 'width' | 'height' | 'colors' | 'night'> & {
    theme: string;
    label: string;
    class?: string;
  };
  let { theme, label, class: classes = '', ...scene }: Props = $props();

  let canvas: HTMLCanvasElement;
  let width = $state(0);
  let height = $state(0);
  // Re-read the CSS colors only when the theme changes.
  const colors = $derived.by(() => {
    void theme;
    return readPalette();
  });

  $effect(() => {
    if (!width || !height) return;
    const dpr = Math.min(2, window.devicePixelRatio);
    const w = Math.round(width * dpr), h = Math.round(height * dpr);
    if (canvas.width !== w || canvas.height !== h) [canvas.width, canvas.height] = [w, h];
    const ctx = canvas.getContext('2d')!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawScene(ctx, { ...scene, width, height, colors, night: theme === 'dark' });
  });
</script>

<canvas
  bind:this={canvas}
  bind:clientWidth={width}
  bind:clientHeight={height}
  class="block w-full {classes}"
>
  {label}
</canvas>
