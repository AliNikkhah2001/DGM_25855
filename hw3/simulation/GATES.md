# DGM HW3 simulation — acceptance gates

Machine: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB), `torch 2.14.0+cu130`.
Evidence date: 2026-12-06. Notebook: `DGM_CHW3.ipynb` (nbclient Restart&Run-All).

| ID | Part | Pts | Done | Evidence |
|----|------|----:|:----:|----------|
| H0 | Name filled | — | ☑ | Cell 1: Ali Nikkhah (Student ID blank — fill before submit) |
| H1 | No stubs | — | ☑ | `rg` on code cells: zero `TO DO` / stub `None`; 0 notebook errors |
| Q1.1 | Imports + CUDA | — | ☑ | stdout: `device: cuda`, GPU name printed |
| Q1.2 | Load CIFAR | — | ☑ | `X_train (50000, 32, 32, 3)` |
| Q1.3 | One-class filter | opt | ☑ | `Selected class 0 (Airplane): 5000 images` |
| Q1.4 | Normalize [-1,1] + tanh note | 5 | ☑ | assert + markdown cell 12 |
| Q1.5 | Generator | 5 | ☑ | MLP stack; out `(B,32,32,3)` |
| Q1.6 | Discriminator | 5 | ☑ | BCEWithLogits + Adam 2e-4 |
| Q1.7 | GAN freeze-D | 10 | ☑ | `d_trainable(False)` on G step |
| Q1.8 | Pre-train 5×5 | 5 | ☑ | `artifacts/figures/q1_pretrain_grid.png` |
| Q1.9 | Train 150 ep | 20 | ☑ | `q1_gan.pt`; final G=1.6566 D=0.4579 |
| Q1.10 | Loss curves + analysis | 5 | ☑ | `q1_loss_curves.png` + markdown cell 25 |
| Q1.11 | Final 5 + eval | 5 | ☑ | ckpt reload → `q1_final_5.png` + markdown cell 28 |
| Q2.4 | one-hot | 5 | ☑ | unit test `Success!` |
| Q2.5 | combine_vectors | 5 | ☑ | unit tests `Success!` |
| Q2.7 | input dims | 10 | ☑ | unit test `Success!` |
| Q2.8 | cGAN train | 20 | ☑ | 40 ep, 18760 steps, `q2_cgan.pt`, recognizable digits |
| Q2.9 | Bonus class/noise | +15 | ☑ | both bonus PNGs + markdown cell 52 |
| P0 | Artifacts on disk | — | ☑ | `ARTIFACTS.md` paths exist |
| P1 | results.html sync | — | ☑ | numbers match notebook / npz |
| P2 | Cold re-exec | — | ☑ | full `nbclient` execute, 24/24 code cells |
| P3 | Ckpt tracked | — | ☑ | `*.pt` via git-LFS in this repo |

## Anti-regression checklist (past HW mistakes)

- [x] No metric claimed without notebook stdout / metrics file
- [x] Final samples generated from **loaded** checkpoint
- [x] No “freshly trained” lie on a load-only path
- [x] Figures saved under `artifacts/` not only `plt.show()`
- [x] `results.html` written in the same change set as the run
- [x] No leftover TODO stubs
