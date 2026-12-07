# Talk

"Learning to Walk", the class-project deck: reveal.js, hand-written HTML for full control over diagrams and motion.

```sh
just talk        # builds data/talk/ via Snakemake, then opens index.html
just talk-draft  # same, from media already on disk: nothing trains; missing media shows "pending"
```

| Key | Action |
| --- | --- |
| `→` / `Space`, `←` | next, previous |
| `F` | fullscreen (`Esc` leaves) |
| `S` | speaker view: notes, timer, next slide |
| `D` | dark mode, remembered across reloads |

- `slides.html`: one `<section>` per slide; `<aside class="notes">` is speaker notes.
  Notes marked `data-human` are the presenters' own words: never rewrite them.
  `data-section` labels the footer; `data-chrome="off"` hides it (title, end).
- `template.html`: theme tokens (paper and charcoal), footer, and the small renderers below. Reveal, KaTeX and fonts load from CDNs.
- Colours: use theme tokens (`var(--walker)`, `var(--rock)`, …), never hex, so both themes work.
- Media: any `src`, `data-src` or `poster` attribute pointing into `data/` is built by Snakemake, then copied in.
  JSON media (episode traces) is embedded in the page, since a deck opened from disk cannot fetch files.
  Selected checkpoint previews are archived as traces in `data/jobs/<job>/trace/preview/`.
  Paths in prose are ignored.
- Learner order everywhere: DreamerV3, TD-MPC2, SAC, PPO.

| Helper | Use |
| --- | --- |
| `.in` | entrance animation, staggered in document order |
| `.panel` (`.key`, `.planned`), `.chip`, `.tag`, `.kicker` | slabs (emphasised, not yet run), pills, labels |
| `.frame` + `.label` / `.verdict` | replay, image or video with overlaid name and outcome |
| `canvas.walker-replay` | recorded evaluation episodes, replayed with lidar; `<source data-src="data/jobs/<job>/trace/<eval>-seed<seed>.json" data-label="TD-MPC2">` per run, played in turn; `data-anchor` (camera), `data-speed`, `data-caption="left\|right\|none"`; `data-bleed` covers the whole slide and runs to the screen edges, so lidar rays are never clipped; per-source `data-level` replaces the caption's "level N" (held-out courses); terrain boxes with open air beneath (head-hitters) hang as slabs; `data-controls` adds ‹ n / N › buttons to step through runs; in a `.frame`, `.label[data-live]` and `.verdict[data-live]` show the playing run's learner, level and outcome |
| `canvas.walker-replay[data-still]` | a trace's whole course to true scale, walker at the start (curriculum panes); `data-from`/`data-to` (m), `data-floor`, `data-finish` (flag) |
| `.figure` | light Matplotlib PNG printed on the paper; inverted in dark mode |
| `.placeholder` | visual still to come |
| `.heatmap` | grid from an inline JSON spec: `columns`, `rows` (`key`, `name`, `values`, `note`, `detail`: small text per cell, `minor`: indented sub-row), `max` |
| `svg.course` | procedural course sketch from `data-terrain` and `data-seed` (approximate; prefer `data-still` replays) |
| `svg.diagram` `.node`, `.edge`, `.rock`, `.ground`, `.strata`, `.math` | diagram parts in the deck's style |
| `.steps` | list whose item lights up with the slide's fragment position |
| `.c-dreamer`, `.c-tdmpc2`, `.c-sac`, `.c-ppo` | learner colours |

- Equations: KaTeX, `\( … \)` inline; `\htmlClass{t-progress}{…}` colours a reward term from the theme.
- PDF: open `index.html?print-pdf` in Chrome/Edge and print.
