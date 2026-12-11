# DGM HW3 simulation artifacts

All claims in `DGM_CHW3.ipynb` and `results.html` map to files below.
Provenance: Kaggle kernel `alinikkhah2001/dgm-hw3-chw3` (Tesla T4, torch 2.11.0+cu130),
executed notebook downloaded as `DGM_CHW3_executed.ipynb` and synced here on 2026-12-11.

Reload Q1 with `torch.load("artifacts/checkpoints/q1_gan.pt")` and Q2 with
`artifacts/checkpoints/q2_cgan.pt` (bonus + final grid use the loaded weights).

## Layout

| Path | Role |
|------|------|
| `artifacts/checkpoints/q1_gan.pt` | Q1 generator + discriminator + loss history (CIFAR airplanes, 150 ep; 30,123,365 B) |
| `artifacts/checkpoints/q2_cgan.pt` | Q2 cGAN weights + loss history (MNIST, 40 ep; 4,019,118 B) |
| `artifacts/metrics/env.json` | python/platform/torch/GPU/seed/matplotlib backend |
| `artifacts/metrics/q1_summary.json` | Q1 config + per-epoch G/D + finals |
| `artifacts/metrics/q2_summary.json` | Q2 config + last-500 / last-2000 / first-500 means |
| `artifacts/metrics/summary.json` | Combined env + q1 + q2 + bonus_seed + reload max-abs-diff (**written by the last notebook cell**) |
| `artifacts/metrics/q1_losses.npz` | `g_losses`, `d_losses` arrays (2,918 B) |
| `artifacts/metrics/q2_losses.npz` | `generator_losses`, `discriminator_losses` (300,718 B) |
| `artifacts/figures/q1_pretrain_grid.png` | 5×5 fakes before training |
| `artifacts/figures/q1_samples_epoch_*.png` | Mid-training grids (epochs 1,25,50,75,100,125,150) |
| `artifacts/figures/q1_loss_curves.png` | G/D epoch curves |
| `artifacts/figures/q1_final_grid.png` | Final 5×5 after ckpt reload |
| `artifacts/figures/q1_final_5.png` | Five evaluated samples |
| `artifacts/figures/q2_step_*_{fake,real,losscurve}.png` | Per-2000-step training grids + running loss (steps 2000…18000) |
| `artifacts/figures/q2_loss_curves.png` | Full-run Q2 G/D curves |
| `artifacts/figures/q2_final_grid_loaded_ckpt.png` | 10×10 from reloaded `q2_cgan.pt` (rows = digits) |
| `artifacts/figures/q2_bonus_fixed_noise_vary_class.png` | Fixed \(z\), classes 0–9 (from `gen_loaded`) |
| `artifacts/figures/q2_bonus_fixed_class_vary_noise.png` | Fixed class 7, varied \(z\) (from `gen_loaded`) |
| `GATES.md` | Acceptance-gate checklist with evidence |
| `TA_AUDIT_2026-12-11.md` | Independent audit (updated after Kaggle sync) |
| `results.html` | Human summary synced to notebook stdout + metrics JSON |

## LFS note

`*.pt` and `*.npz` are listed in `.gitattributes` for git-LFS. This folder currently holds the
**full binary** files pulled from Kaggle output (not pointer stubs).

`fill_and_prepare.py` is provenance only — **do not re-run it on the executed notebook** (it clears all saved outputs).

## Data

- CIFAR-10 / MNIST downloaded on Kaggle under `/tmp/hw3_data` (`DATA_ROOT` in the notebook).

## Stack note

Q1 uses **PyTorch**. Run env: Tesla T4, `torch 2.11.0+cu130`, `%matplotlib inline` (42 embedded PNGs in the notebook).
