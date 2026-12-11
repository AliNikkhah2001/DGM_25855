# DGM HW3 simulation — acceptance gates

Machine: Kaggle Tesla T4 (15.64 GB), `torch 2.11.0+cu130`, kernel `alinikkhah2001/dgm-hw3-chw3` (COMPLETE).
Evidence date: 2026-12-11 (Kaggle GPU Restart & Run All via nbclient wrapper; executed notebook synced to repo).
Notebook: `DGM_CHW3.ipynb` (26/26 code cells executed, 0 errors, 42 embedded PNGs).

Legend: ☑ verified against saved outputs/files · ◐ true but weaker than first claimed · ☐ not done.

| ID | Part | Pts | Done | Evidence |
|----|------|----:|:----:|----------|
| H0 | Name / ID filled | — | ☑ | Cell 1: Ali Nikkhah / 405207341 |
| H1 | No stubs | — | ☑ | `rg` on code cells: zero `TO DO` / stub `None`; only the handout's own instruction text mentions TODO |
| Q1.1 | Imports + CUDA | — | ☑ | stdout: `device: cuda`, GPU `Tesla T4`, VRAM 15.64; `q1_seed: 42` + `env.json` |
| Q1.2 | Load CIFAR | — | ☑ | `X_train (50000, 32, 32, 3)` |
| Q1.3 | One-class filter | opt | ☑ | `Selected class 0 (Airplane): 5000 images` |
| Q1.4 | Normalize [-1,1] + tanh note | 5 | ☑ | assert `[-1, 1]` + markdown cell 12 (same-scale / zero-centred) |
| Q1.5 | Generator | 5 | ☑ | MLP 100→512→1024→3072, LeakyReLU(0.2), tanh; out `(B,32,32,3)` |
| Q1.6 | Discriminator | 5 | ☑ | MLP 3072→1024→512→256→1, **logits + `BCEWithLogitsLoss`**, Adam 2e-4 β=(0.5,0.999) |
| Q1.7 | GAN freeze-D | 10 | ☑ | `d_trainable(False)` around the G step |
| Q1.8 | Pre-train 5×5 | 5 | ☑ | `artifacts/figures/q1_pretrain_grid.png` + embedded |
| Q1.9 | Train 150 ep | 20 | ☑ | stdout epochs 1/25/…/150, final **G=1.6637 D=0.4447** (= `q1_summary.json` / `summary.json`) |
| Q1.10 | Loss curves + analysis | 5 | ☑ | `q1_loss_curves.png` + markdown cell 25 quotes this run’s printed epoch numbers |
| Q1.11 | Final 5 + eval | 5 | ☑ | ckpt reload → `q1_final_5.png`, `q1_final_grid.png`; markdown cell 28 matches PNGs (speckle / ~half plane-like). Quality modest (MLP) but evidence complete |
| Q2.4 | one-hot | 5 | ☑ | unit test `Success!` |
| Q2.5 | combine_vectors | 5 | ☑ | unit tests `Success!` |
| Q2.7 | input dims | 10 | ☑ | unit test `Success!` → G in 74, D in-channels 11 |
| Q2.8 | cGAN train | 20 | ☑ | 40 ep, 18760 steps; step 18000 G=1.0791 D=0.5820; **per-2000-step fake/real/losscurve PNGs saved + embedded**; `q2_loss_curves.png`; digits clearly recognizable by step ~8000–18000 |
| Q2.9 | Bonus class/noise | +15 | ☑ | both bonus PNGs from **`gen_loaded`** (reloaded `q2_cgan.pt`); digits 0–9 legible; fixed-class-7 varies |
| P0 | Artifacts on disk | — | ☑ | 42 PNGs + real `.pt` (30,123,365 / 4,019,118 B) + `env.json` / `q1_summary.json` / `q2_summary.json` / `summary.json` + npz |
| P1 | results.html sync | — | ☑ | Q1 finals + Q2 step-18000 + **last-500 means printed in notebook stdout** (JSON dump) and in `summary.json` — all match `results.html` |
| P2 | Cold re-exec | — | ☑ | Kaggle nbclient: 26/26 code cells, 0 errors; **Q1 and Q2** reload from ckpt (`max \|gen−gen_loaded\| = 1.19e-7`) |
| P3 | Ckpt tracked | — | ☑ | `*.pt`/`*.npz` via git-LFS (`.gitattributes`); this sync has full binary files from Kaggle output |

## Anti-regression checklist (past HW mistakes)

- [x] No metric in `results.html` without notebook stdout / metrics file
- [x] Q1 **and** Q2 final samples generated from a **loaded** checkpoint
- [x] No “freshly trained” lie on a load-only path
- [x] Figures saved under `artifacts/` (incl. Q2 in-loop grids + loss plot)
- [x] `results.html` rewritten for the 2026-12-11 Kaggle run
- [x] No leftover TODO stubs in code cells
- [x] Notebook has embedded images (`%matplotlib inline`, 42 PNGs)
- [x] Student ID filled — Ali Nikkhah / 405207341

## Closed by Kaggle GPU re-run (2026-12-11)

1. `%matplotlib inline` + savefig; Q2 per-2000-step grids + loss curve on disk and embedded.
2. Q2 reload cell before bonus; last-500 means + seeds/lr/env printed and written to `artifacts/metrics/*.json`.
