# CHW-1 — MADE and gated PixelCNN

Coding half of Homework 1. Run the notebook or `chw1_impl.py` from this directory. The first run downloads MNIST into `data/` (keep MNIST out of any submission zip).

```bash
python3 chw1_impl.py
```

## What was trained

Splits are the real MNIST split: 60,000 train and 10,000 test.

**MADE.** Two hidden layers of 512, 10 epochs, masks redrawn every batch. Final test NLL ≈ 0.304 bits/dim (uniform Bernoulli = 1). The notebook prints the recorded epoch log from `outputs/made.pt` even when it does not retrain.

**Inpainting.** Observed pixels stay fixed. A hole that removes the ink has nothing useful to copy; a smaller hole with border context fills from that border.

**FGSM / MADE detector.** ε=0.3 drops the supplied CNN from ~97.6% to ~10% on continuous grayscale. MADE is scored only after the same 0.5 binarization used in training, so those NLLs are Bernoulli likelihoods — not grayscale likelihoods. After thresholding, very few pixels flip, so MADE does not separate clean vs adversarial.

**PixelCNN (reported).** Five gated layers, 48 channels, 7×7 stacks, **pure cross-entropy for 6 epochs** (`outputs/pixelcnn_e6.pt`). Test NLL ≈ **0.170** bits/dim (uniform 4-level = 2.0). An ink-weighted fine-tune (`outputs/pixelcnn.pt`) is only an ablation.

Receptive field on an untrained net at (14,14): future leak = 0, past coverage **384/406** (22 past pixels sit outside the depth-limited cone). I do not claim full past-canvas coverage.

Conditional 10×10 grid from the pure-CE checkpoint (seed 7): target CNN reads **87/100** labels correctly (`outputs/conditional_samples.png`).

Optional `class_to_logits` is a zero-initialized direct class→logit bias on top of the usual gated embedding conditioning; checkpoints were trained with it enabled.
