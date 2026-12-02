# Talk

Class-project deck: reveal.js, hand-written HTML for full control over diagrams and motion.

```sh
just talk        # builds data/talk/ via Snakemake, then opens index.html
```

- `slides.html`: one `<section>` per slide; `<aside class="notes">` is speaker notes (press `S`).
  `data-section` labels the footer; `data-chrome="off"` hides it (title, end).
- `template.html`: theme, footer/navigation, and the small renderers below. Reveal, KaTeX and fonts load from CDNs.
- Media: any `src`, `data-src` or `poster` attribute pointing into `data/` is built by Snakemake, then copied in.
  Prefer `data-src` for videos (lazy): `<video data-src="data/jobs/<job>/render/<eval>/episode-0000.mp4" data-autoplay loop muted playsinline>`.
  Paths in prose are ignored.

| Helper | Use |
| --- | --- |
| `.in` | entrance animation, staggered in document order |
| `.panel`, `.chip`, `.tag`, `.kicker` | cards, pills, labels |
| `.frame` + `.label` / `.verdict` | video or image with overlaid name and outcome |
| `.figure` | light Matplotlib PNG shown dark (inverted lightness, same hues) |
| `.placeholder` | visual still to come |
| `.heatmap` | grid from an inline JSON spec: `columns`, `rows` (`key`, `name`, `values`, `note`), `max` |
| `svg.course` | procedural course thumbnail from `data-terrain` (curriculum fields) and `data-seed` |
| `canvas.walker-scene` | animated procedural walker with lidar |
| `.steps` | list whose item lights up with the slide's fragment position |
| `.c-tdmpc2`, `.c-dreamer`, `.c-sac`, `.c-ppo` | learner colours; fixed order, validated for the dark surface |

- Equations: KaTeX, `\( … \)` inline.
- PDF: open `index.html?print-pdf` in Chrome/Edge and print.
