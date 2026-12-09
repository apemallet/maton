<script lang="ts">
  import { overheadBoxes } from './replay';
  import type { Course } from './types';

  let { course, class: classes = '' }: { course: Course; class?: string } = $props();

  const overhead = $derived(overheadBoxes(course.terrain));
  const width = $derived(course.finish + 1);
</script>

<!-- The course's cross-section. y is flipped: SVG grows downward. -->
<svg class={classes} viewBox="-0.5 -1.45 {width} 1.85" preserveAspectRatio="none" aria-hidden="true">
  {#each course.terrain as box, i (i)}
    {@const [x0, x1, z0, z1] = box}
    <rect
      x={x0}
      y={-z1}
      width={x1 - x0 + 0.02}
      height={overhead.has(box) ? z1 - z0 : Math.max(0, z1 + 3)}
      fill={overhead.has(box) ? 'var(--terrain)' : 'var(--strata)'}
    />
  {/each}
  <rect x={course.finish} y="-1.1" width={width / 140} height="1.1" fill="var(--accent)" />
  <path d="M{course.finish} -1.1 l{width / 18} 0.2 l{-width / 18} 0.2z" fill="var(--accent)" />
</svg>
