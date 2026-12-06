# DGM HW3 simulation artifacts

All claims in `DGM_CHW3.ipynb` and `results.html` map to files below.
Reload Q1 with `torch.load("artifacts/checkpoints/q1_gan.pt")` and Q2 with
`artifacts/checkpoints/q2_cgan.pt`.

## Layout

| Path | Role |
|------|------|
| `artifacts/checkpoints/q1_gan.pt` | Q1 generator + discriminator + loss history (CIFAR airplanes, 150 ep) |
| `artifacts/checkpoints/q2_cgan.pt` | Q2 cGAN weights + loss history (MNIST, 40 ep) |
| `artifacts/metrics/q1_losses.npz` | `g_losses`, `d_losses` arrays |
| `artifacts/metrics/q2_losses.npz` | `generator_losses`, `discriminator_losses` |
| `artifacts/figures/q1_pretrain_grid.png` | 5×5 fakes before training |
| `artifacts/figures/q1_samples_epoch_*.png` | Mid-training grids |
| `artifacts/figures/q1_loss_curves.png` | G/D epoch curves |
| `artifacts/figures/q1_final_grid.png` | Final 5×5 after ckpt reload |
| `artifacts/figures/q1_final_5.png` | Five evaluated samples |
| `artifacts/figures/q2_bonus_fixed_noise_vary_class.png` | Fixed \(z\), classes 0–9 |
| `artifacts/figures/q2_bonus_fixed_class_vary_noise.png` | Fixed class 7, varied \(z\) |
| `GATES.md` | Acceptance-gate checklist with evidence |
| `results.html` | Human summary synced to notebook metrics |

## Data

- CIFAR-10: `./data` (local cache / symlink; `download=True` safe if missing)
- MNIST: `./MNIST` via torchvision `root='.'`

## Stack note

Q1 uses **PyTorch** (handout allows TF/Keras or PyTorch). This machine has Torch+CUDA; TensorFlow was not installed.
