# Interactive theory slides

Fullscreen, full-width HTML session with TOC, prev/next controls, KaTeX, source chips, and video links. Content is catalog-driven so you can add modules without editing the shell.

**Student-walkthrough standard.** Every topic deck (00–10) follows the shared format in [`courses/_shared/student-walkthrough/README.md`](../../../_shared/student-walkthrough/README.md) and root [`AGENTS.md`](../../../../AGENTS.md): orient → warm-up → derivation with italic *why* → course bridge → corner/what-if → practice → short HW sample (link to walkthrough) → further study. Prefer more slides over one mega-slide; use box classes `think|example|practice|intuition|result|whatif|watch|prereq|hwq|hwsol`.

## Run locally

From the course root:

```bash
python3 study/slides/serve.py
```

Open [http://127.0.0.1:8765/study/slides/](http://127.0.0.1:8765/study/slides/).

Keyboard: `←` `→` or Space, `T` contents, `S` sources, `F` fullscreen.

## Layout

| Path | Role |
|---|---|
| `index.html` / `slides.css` / `platform.js` | Shell (do not fork per topic) |
| `catalog.json` | Module → deck index |
| `decks/*.json` | Slide bodies (HTML + KaTeX + links) |
| `sources/index.json` | Global further-reading library |
| `sources/papers/` | Mirrored open-access PDFs |
| `tools/build_decks.py` | Regenerates decks + catalog from Python |
| `tools/fetch_sources.py` | Downloads arXiv PDFs |
| `serve.py` | Localhost server for the course root |

## Add a new topic

1. Add a `deck_my_topic()` function in `tools/build_decks.py` returning `{id, title, slides:[...]}`.
2. Append it to the right module in `MODULES`.
3. Run `python3 study/slides/tools/build_decks.py`.
4. Optionally add papers/videos to `sources/index.json` and `fetch_sources.py`.
5. Refresh the browser.

Each slide object:

```json
{
  "title": "Slide title",
  "html": "<p>...</p>\\[\\mu\\]...",
  "sources": [{"label": "...", "href": "...", "kind": "paper|local"}],
  "videos": [{"label": "...", "href": "https://..."}]
}
```

Use box classes already styled: `prereq`, `def`, `result`, `intuition`, `watch`, `sources`, plus walkthrough roles `think`, `example`, `practice`, `whatif`, `hwq`, `hwsol`.

## Curriculum order

0. Session · 1. Calculus · 2. Linear algebra · 3. Convexity · 4. Probability · 5. KL · 6. Gaussians & MC · 7. VAEs · 8. Hierarchical · 9. Flows · 10. Homework bridge

Copyrighted books are linked, not redistributed. Papers under `sources/papers/` are open arXiv PDFs.
