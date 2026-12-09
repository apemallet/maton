# Replay site

[bottwalker.pages.dev](https://bottwalker.pages.dev) replays recorded episodes in the browser,
so results can be shared without committing videos. SvelteKit + Tailwind, fully static.

```text
recorded episodes (eval/) → data/web/ (index.json + traces) → web/ → Cloudflare Pages
                            src/maton/web.py, committed        CI on push
```

## Publish new results

```sh
just job biped-ppo-v4   # evaluations record episodes
just web-data           # rebuild data/web
git add data/web && git commit -m "data(web): add replays" && git push
```

- Every episode in a job's `render = [...]` is published, once recorded. Smoke jobs are not.
- Replays on identical terrain and physics are grouped into one "course" and raced.
- A replay is roughly 50 KB of joint positions.

## Develop

Needs Node (`nix develop` provides it).

```sh
just web        # dev server
just web-test   # typecheck, test, build (what CI runs)
```

| File | |
|---|---|
| `web/src/routes/+page.svelte` | Page layout and playback state |
| `web/src/lib/draw.ts`, `scenery.ts` | Canvas renderer (terrain, walker, lidar, backdrop) |
| `web/src/lib/replay.ts` | Pure logic: sampling, lidar, camera, grouping |
| `web/src/lib/types.ts` | Shape of `data/web`; keep in step with `src/maton/web.py` |

## Deploy

`.github/workflows/web.yml` runs on pushes touching `web/` or `data/web/`.
`main` goes to production; other branches get preview URLs.

One-time setup:

1. Cloudflare → Account settings → Account API tokens → create a custom token with
   **Account · Cloudflare Pages · Edit**.
2. Store it and the account ID (in the dashboard URL: `dash.cloudflare.com/<account-id>`):
   ```sh
   gh secret set CLOUDFLARE_API_TOKEN    # paste when prompted
   gh secret set CLOUDFLARE_ACCOUNT_ID
   ```
3. `gh workflow run web --ref main`

The Pages project is `bottwalker`, with production branch `main`.
