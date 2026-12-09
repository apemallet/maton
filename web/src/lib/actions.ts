/** Rise into place the first time the element scrolls into view. */
export function reveal(node: HTMLElement, delay = 0) {
  node.classList.add('reveal');
  node.style.transitionDelay = `${delay}ms`;
  const observer = new IntersectionObserver(
    ([entry]) => {
      if (!entry.isIntersecting) return;
      node.classList.add('shown');
      observer.disconnect();
    },
    { rootMargin: '0px 0px -8% 0px' }
  );
  observer.observe(node);
  return { destroy: () => observer.disconnect() };
}

/** Report whether the element is on screen, so off-screen animation can rest. */
export function onscreen(node: HTMLElement, report: (visible: boolean) => void) {
  // "On screen" means it reaches the upper 70%, not just peeking in at the bottom.
  const observer = new IntersectionObserver(([entry]) => report(entry.isIntersecting), {
    rootMargin: '0px 0px -30% 0px'
  });
  observer.observe(node);
  return { destroy: () => observer.disconnect() };
}

export const reducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
