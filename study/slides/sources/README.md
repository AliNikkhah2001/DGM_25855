# Sources library

Open-access papers live in `papers/`. Course lecture PDFs stay in `../../lectures/` and are linked from `index.json`.

## What is downloaded here

Only freely redistributable arXiv / open proceedings PDFs. Copyrighted textbooks (Tomczak, Murphy print editions, Bishop) are **linked**, not copied.

| File | Paper |
|---|---|
| `kingma-welling-aevb.pdf` | Auto-Encoding Variational Bayes |
| `kingma-welling-vae-tutorial.pdf` | Introduction to VAEs (FnT) |
| `realnvp.pdf` | Density Estimation Using Real NVP |
| `glow.pdf` | Glow |
| `flowpp.pdf` | Flow++ |
| `maf.pdf` | Masked Autoregressive Flow |
| `nice.pdf` | NICE |

## Refresh downloads

From the course root:

```bash
python3 study/slides/tools/fetch_sources.py
```

## Add a source

1. Place a freely licensed PDF in `papers/` **or** add an external URL.
2. Append an object to the matching array in `index.json`.
3. Optionally reference it from a slide's `sources` / `videos` field in `tools/build_decks.py`, then rebuild decks.
