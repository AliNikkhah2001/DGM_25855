# DGM HW2 — TA final audit (ordered)

Scope: theory + VAE + Flow. **Live tree was subsequently fixed** (CUDA re-eval + theory deepen). Historical flaw list kept for traceability; see `courses/_shared/hw-fix-campaign/FIXLIST.md` for status.
Audit date: 2026-12-04.

Canonical Flow metrics (live CSV, 2026-12-03):

| category | train_n | fused pixel AUROC | image AUROC |
|----------|--------:|------------------:|------------:|
| tile     | 230     | 0.8485            | 0.8921      |
| hazelnut | 30      | 0.9759            | 0.9935      |

> Older notes (0.9429 / 0.8857 / 0.8286) are **superseded** — not in live CSV or Flow I.7 markdown.

Severity: **blocker** → **major** → **minor** → **nit**.

---

## Blocker

1. **`simulation/results.html` stale vs CSV**  
   Tile HTML **0.836 / 0.887** vs CSV **0.8485 / 0.8921**; **no hazelnut**; mtime Nov 30 vs CSV Dec 3.  
   Fashion VAE test **221.50 / 15.38** claimed without matching notebook stdout.

2. **VAE Part I held-out test metrics missing from live saved outputs**  
   Live notebook: no `Held-out test:` line. **Overnight fixed re-eval:** BCE **221.50**, KL **15.38** (`fixed/overnight/vae_test_metrics.json`) — matches stale `results.html` claim; inject into `fixed/simulation/VAE.ipynb` only.

3. **Flow I.7 stdout incomplete**  
   Only `tile` banner + CSV path; **no hazelnut banner**; code never prints AUROC (evidence is CSV + markdown only).

---

## Major

4. **`theory/solutions-walkthrough.md` stub** (~129 words) — full walkthrough is `solutions.md`; AGENTS packaging incomplete.  
5. **“Detailed walkthrough” links** point at stub / HTML while long form is `solutions.md`.  
6. **Hazelnut repair** (30 train images) documented in notebook + `TRAIN_SPLIT_NOTE.txt` but **not** in `results.html` / index.  
7. **VAE cell output/source desync** — stream text from older cell version.  
8. **`fixed/` mirror** byte-identical stale `results.html` until regenerated.

---

## Minor (incl. already noted)

9. Index links `solutions.md` twice.  
10. `results.html` missing hazelnut figure / AUPRC ~0.305.  
11. Flow never prints AUROC by design — assignment evidence thin in stdout.  
12. `plt.show()` under Agg → UserWarning in Flow.  
13. Theory HTML sparse “Further”; no micro-quizzes.  
14. Part III β=0.25 easy to confuse with Part I ELBO in results skim.  
15. `hazelnut_repaired_backup/` duplicate tree.  
16. Large checkpoints may be absent on Pages.  
17. Brick AUROC HTML **0.912** vs stdout **0.9123**.  
18. CSV only tile+hazelnut (OK if named).  
19. (Known) VAE checkpoint replay without re-train — documented.  
20. (Known) Hazelnut download failures → repaired — documented in note file.  
21. Course code strings mixed (25732 / 25855).  
22. SVGs: **present** under `theory/figures/` (prior “missing SVG” claim was wrong).

---

## Nit

23. CSV vs markdown float rounding.  
24. `SEED=314` not re-printed every section.  
25. Colab/Kaggle path commentary inconsistent.  
26. “Displayed subset illustration only” easy to misread vs full-test eval.

---

## What is OK

- Theory math in `solutions.md` + HTML + TeX/PDF; figures present.  
- Flow I.7 **markdown ↔ CSV** match.  
- VAE Part III held-out metrics in stdout; no `NotImplementedError`.  
- Brick AUROC ~0.9123; STL diagnostics present.
