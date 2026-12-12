# DGM HW2 — final version

Executed notebooks for DGM Practical Assignment 2 (Notebook 1: VAE, Notebook 2: Normalizing Flows). Every output in the notebooks comes from one top-to-bottom run on Kaggle (2× Tesla T4, Python 3.13.16, PyTorch 2.11.0+cu130) on 2026-12-04. Only markdown cells were edited after the run (written answers and the Reproducibility cell); outputs are exactly as executed, and code cells are unchanged except for the text of one assertion message in the VAE optimizer-step check (no change in logic).

## Contents

| Folder | Notebook | Kaggle kernel (private) | Run wall time |
|---|---|---|---|
| `VAE/` | `dgm-hw2-vae.ipynb` (+ `.html`, `.pdf`) | [meysamaghili425354/dgm-hw2-vae](https://www.kaggle.com/code/meysamaghili425354/dgm-hw2-vae) | 289.2 s |
| `Flow/` | `dgm-hw2-flow.ipynb` (+ `.html`, `.pdf`) | [meysamaghili425354/dgm-hw2-flow](https://www.kaggle.com/code/meysamaghili425354/dgm-hw2-flow) | 1327.8 s |

Each folder contains:

- the notebook as `.ipynb`, `.html` (images embedded) and `.pdf`;
- `assets/` — every figure the run saved;
- `run_artifacts/` — the run's `/kaggle/working` output: checkpoints with `.meta.json` (config, seeds, data split, final metrics), `metrics/` (metrics.json, split indices, environment.json), `logs/` (training histories), `samples/`, the per-part output folders used by the notebook, `run_log.txt`, `kaggle_kernel_stdout.log`, and `manifest.json` / `manifest.csv` with the sha256 of every file the run wrote.

Large files that are not in this folder (the per-pixel MVTec test score maps, listed in `Flow/run_artifacts/EXCLUDED.txt`) are in the public Kaggle dataset **[meysamaghili425354/dgm-hw2-artifacts](https://www.kaggle.com/datasets/meysamaghili425354/dgm-hw2-artifacts)**, which holds the complete output of both runs.

## Verifying the runs

```
python3 verify_manifest.py VAE/run_artifacts
python3 verify_manifest.py Flow/run_artifacts
```

The manifest was written inside the Kaggle run. Three entries are expected not to match: `run_log.txt` and `metrics/section_times.json` (the last cell appends to them after hashing) and `__notebook__.ipynb` (Kaggle's own copy of the notebook, not part of the output). Files listed in `EXCLUDED.txt` are reported separately; to check them too:

```
kaggle datasets download -d meysamaghili425354/dgm-hw2-artifacts --unzip -p artifacts
python3 artifacts/verify_manifest.py artifacts/vae
python3 artifacts/verify_manifest.py artifacts/flow
```

## Key results (from the runs)

- **VAE:** Fashion-MNIST test BCE 221.61 / KL 15.20 nats/image; off-mode fraction Normal prior 28.4% vs mixture prior 3.2% (reference 0.6%); missing-pixel MSE (clean vs denoising VAE) dropout 0.50: 0.03333 vs 0.01069, square 0.40: 0.12219 vs 0.05476; clean BCE 63.84 vs 68.65.
- **Flow:** brick pixel AUROC 0.9141; MVTec fused pixel / image AUROC: tile 0.8426 / 0.8918, hazelnut 0.9800 / 0.8836, wood 0.9488 / 0.9614, bottle 0.9747 / 0.9976 (official splits); colorization held-out NLL/dim −3.4107, sampled vs true mean |U,V| 0.0196 vs 0.0370.
