#!/usr/bin/env python3
"""Fill DGM_CHW3.ipynb student cells (PyTorch for Q1+Q2). Does not train.

WARNING: re-running this script clears ALL saved cell outputs (set_src resets outputs). Do not run it on the
executed notebook; it is kept only as provenance of the cell sources. Cell 51 / display_step in the notebook
were further hand-adjusted, so this file is not a byte-exact source of the final notebook.
"""
from __future__ import annotations

import json
from pathlib import Path

NB = Path(__file__).resolve().parent / "DGM_CHW3.ipynb"
ART = Path(__file__).resolve().parent / "artifacts"


# Markdown answers (kept in sync with the executed notebook; TA-audit 2026-12-11).
MD_TEXT = {12: '> **Why `tanh` on the Generator output?** The real pixels were rescaled to **[-1, 1]**, so the Generator must be able to produce exactly that range. `tanh` is bounded in (-1, 1) and zero-centred, so real and fake pixels live on the same scale and the Discriminator cannot separate them just by their range or mean. A sigmoid gives (0, 1) and fights the normalization; an unbounded linear output can leave the valid image range (and would need a clip). With small initial weights `tanh` starts near 0, i.e. mid-grey noise, which is what the pre-training grid shows.\n', 25: '> **Training dynamics.** The Discriminator loss printed here is the *average* of its real and fake BCE terms, so a completely confused D would give ln 2 ≈ 0.693 for **both** curves (D outputs logits; the sigmoid is folded into `BCEWithLogitsLoss`, the same function as Dense(1)+Sigmoid+BCE but numerically stabler). Printed values at epochs 1 / 25 / 50 / 100 / 150: G = 0.82 / 1.65 / 1.40 / 1.37 / 1.66, D = 0.45 / 0.48 / 0.53 / 0.56 / 0.44. G jumps to ≈2.15 around epoch 10 while D learns to reject the initial noise, then settles around 1.3–1.5 with D at ≈0.48–0.56: D is consistently *ahead* (G ≫ 0.69, D < 0.69) but not winning outright, and samples keep gaining structure (silhouettes, horizon bands) between the epoch-25, 75 and 150 grids, together with more colour speckle. From epoch 100 to 150 G creeps up (1.37 → 1.66) and D falls (0.56 → 0.44): the 3.8M-parameter MLP discriminator is slowly overpowering the generator, probably by fitting the only 5000 training airplanes, so training much longer is unlikely to help. No NaNs, no D → 0 collapse, and G never stayed at noise. GAN losses are not expected to converge to a number; they only show the game is balanced enough to keep learning.\n', 28: '> **Final image evaluation (airplanes; 5 samples from the reloaded checkpoint, plus the 5×5 grid).** **Sharpness:** low. The samples are blurry silhouettes; global layout (light sky-like background, a dark elongated fuselage/wing bar, a horizon band) is there, fine edges are not. **Diversity:** reasonable — different backgrounds (grey, white, blue, dark), orientations and body sizes, and no repeated sample in the 5×5 grid, so no obvious mode collapse. **Artifacts:** strong high-frequency colour speckle (an MLP generator has no spatial weight sharing to smooth neighbouring pixels) and a few frames with no clear object (near-blank white/blue). **Class resemblance:** by eye roughly half of the 25 grid samples read as a plane in the sky at a glance (dark elongated body on a light background); the rest are ambiguous scenes. So it has learned the class colour statistics and a rough ‘plane in sky’ layout, not photo-realistic detail; a convolutional (DCGAN-style) generator would be the next step. (Qualitative judgement from the saved PNGs; no FID/IS computed.)\n', 52: '> - **What does the class vector control?** The digit **identity** (0–9). With fixed noise, changing the one-hot class walks through different numerals in a consistent “handwriting”.\n> - **What does the noise vector control?** Within-class **style** (stroke thickness, slant, shape of the hook/crossbar). With fixed class, different $z$ yield varied samples of the same digit.\n> - **How does this compare to the unconditional GAN from Question 1?** Q1 has no class channel — one noise vector mixes identity and style, and we restricted data to one CIFAR class to make learning easier. The cGAN **factors** control: class selects what to draw, noise selects how it looks.\n'}


def md(s: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True) if s.endswith("\n") else [l + "\n" for l in s.split("\n")]}


def code(s: str) -> dict:
    lines = s.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": lines,
    }


def set_src(cell: dict, text: str) -> None:
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    cell["source"] = lines
    if cell["cell_type"] == "code":
        cell["outputs"] = []
        cell["execution_count"] = None


def main() -> None:
    ART.mkdir(parents=True, exist_ok=True)
    (ART / "figures").mkdir(exist_ok=True)
    (ART / "checkpoints").mkdir(exist_ok=True)
    (ART / "metrics").mkdir(exist_ok=True)

    nb = json.loads(NB.read_text())
    cells = nb["cells"]
    assert len(cells) == 53, len(cells)

    set_src(
        cells[1],
        "**Name:** `Ali Nikkhah` | **Student ID:** `405207341` *(fill before course submit)*\n\n"
        "**Public artifacts:** see [`ARTIFACTS.md`](ARTIFACTS.md) and [`results.html`](results.html). "
        "Figures/checkpoints under `artifacts/`.\n\n---",
    )

    # Q1 uses PyTorch (handout allows TF/Keras or PyTorch; TF not installed on this CUDA box).
    set_src(
        cells[5],
        '''# Q1 implemented in PyTorch (handout allows TensorFlow/Keras *or* PyTorch).
# TensorFlow is not installed on this machine; CUDA is available via torch.
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ART_DIR = Path("artifacts")
FIG_DIR = ART_DIR / "figures"
CKPT_DIR = ART_DIR / "checkpoints"
MET_DIR = ART_DIR / "metrics"
for d in (FIG_DIR, CKPT_DIR, MET_DIR):
    d.mkdir(parents=True, exist_ok=True)

print(f"torch {torch.__version__}")
print(f"device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM_GB: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f}")
''',
    )

    set_src(
        cells[7],
        '''# CIFAR-10 via torchvision — use raw uint8 arrays (fast)
_cifar = datasets.CIFAR10(root="./data", train=True, download=True)
X_train = _cifar.data.astype(np.float32) / 255.0  # NHWC in [0,1]
y_train = np.array(_cifar.targets, dtype=np.int64).reshape(-1, 1)
print("X_train", X_train.shape, "y_train", y_train.shape, "range", float(X_train.min()), float(X_train.max()))
''',
    )

    set_src(
        cells[9],
        '''class_id = 0  # Airplane
CLASS_NAMES = ["Airplane","Automobile","Bird","Cat","Deer","Dog","Frog","Horse","Ship","Truck"]

mask = (y_train.reshape(-1) == class_id)
X_class = X_train[mask]
print(f"Selected class {class_id} ({CLASS_NAMES[class_id]}): {len(X_class)} images")
''',
    )

    set_src(
        cells[11],
        '''# Map [0,1] tensors from torchvision → [-1, 1] for tanh generator output
X = X_class.astype(np.float32) * 2.0 - 1.0
print("normalized range:", float(X.min()), float(X.max()), "shape", X.shape)
assert X.min() >= -1.01 and X.max() <= 1.01
''',
    )

    set_src(
        cells[12],
        MD_TEXT[12],
    )

    set_src(
        cells[14],
        '''latent_dim = 100

class Q1Generator(nn.Module):
    """MLP generator matching the suggested Dense→LeakyReLU→tanh→Reshape stack."""
    def __init__(self, z_dim=100):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, 3072),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z).view(-1, 32, 32, 3)

generator = Q1Generator(latent_dim).to(DEVICE)
print(generator)
z_test = torch.randn(2, latent_dim, device=DEVICE)
print("G out", tuple(generator(z_test).shape))
''',
    )

    set_src(
        cells[16],
        '''class Q1Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 32 * 3, 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        # x: NHWC → logits
        return self.net(x)

discriminator = Q1Discriminator().to(DEVICE)
bce = nn.BCEWithLogitsLoss()
lr_q1 = 2e-4
opt_d = torch.optim.Adam(discriminator.parameters(), lr=lr_q1, betas=(0.5, 0.999))
opt_g = torch.optim.Adam(generator.parameters(), lr=lr_q1, betas=(0.5, 0.999))
print(discriminator)
''',
    )

    set_src(
        cells[18],
        '''# "Build the GAN": G step uses D with requires_grad disabled (frozen D), same as Keras trainable=False
def d_trainable(flag: bool) -> None:
    for p in discriminator.parameters():
        p.requires_grad = flag

print("GAN training helpers ready (freeze D on generator updates).")
''',
    )

    set_src(
        cells[20],
        '''@torch.no_grad()
def show_q1_grid(tensors_nhwc, path, nrow=5, title=None):
    """tensors_nhwc in [-1,1], shape (N,H,W,C)."""
    imgs = ((tensors_nhwc.detach().cpu().numpy() + 1) / 2).clip(0, 1)
    n = imgs.shape[0]
    fig, axes = plt.subplots(nrow, nrow, figsize=(6, 6))
    for i, ax in enumerate(axes.flat):
        if i < n:
            ax.imshow(imgs[i])
        ax.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print("saved", path)

generator.eval()
z0 = torch.randn(25, latent_dim, device=DEVICE)
fake0 = generator(z0)
show_q1_grid(fake0, FIG_DIR / "q1_pretrain_grid.png", title="Q1 fake images before training")
generator.train()
''',
    )

    set_src(
        cells[22],
        '''# Train Q1 GAN
batch_size = 128
n_epochs = 150
X_t = torch.from_numpy(X)  # NHWC float32 [-1,1]
loader = DataLoader(TensorDataset(X_t), batch_size=batch_size, shuffle=True, drop_last=True)

g_losses, d_losses = [], []
fixed_z = torch.randn(25, latent_dim, device=DEVICE)

print(f"Training Q1 on class {class_id} ({CLASS_NAMES[class_id]}), "
      f"n={len(X_t)}, epochs={n_epochs}, batch={batch_size}, device={DEVICE}")

for epoch in range(1, n_epochs + 1):
    g_sum = d_sum = 0.0
    steps = 0
    for (real,) in loader:
        real = real.to(DEVICE)
        b = real.size(0)
        valid = torch.ones(b, 1, device=DEVICE)
        fake_lbl = torch.zeros(b, 1, device=DEVICE)

        # --- Discriminator ---
        d_trainable(True)
        opt_d.zero_grad(set_to_none=True)
        z = torch.randn(b, latent_dim, device=DEVICE)
        fake = generator(z).detach()
        loss_real = bce(discriminator(real), valid)
        loss_fake = bce(discriminator(fake), fake_lbl)
        loss_d = 0.5 * (loss_real + loss_fake)
        loss_d.backward()
        opt_d.step()

        # --- Generator (D frozen) ---
        d_trainable(False)
        opt_g.zero_grad(set_to_none=True)
        z = torch.randn(b, latent_dim, device=DEVICE)
        gen_imgs = generator(z)
        loss_g = bce(discriminator(gen_imgs), valid)
        loss_g.backward()
        opt_g.step()

        g_sum += loss_g.item()
        d_sum += loss_d.item()
        steps += 1

    g_epoch, d_epoch = g_sum / steps, d_sum / steps
    g_losses.append(g_epoch)
    d_losses.append(d_epoch)
    if epoch == 1 or epoch % 10 == 0 or epoch == n_epochs:
        print(f"epoch {epoch:3d}/{n_epochs}  G={g_epoch:.4f}  D={d_epoch:.4f}")
        generator.eval()
        with torch.no_grad():
            show_q1_grid(
                generator(fixed_z),
                FIG_DIR / f"q1_samples_epoch_{epoch:03d}.png",
                title=f"Q1 samples epoch {epoch}",
            )
        generator.train()

ckpt_path = CKPT_DIR / "q1_gan.pt"
torch.save({
    "generator": generator.state_dict(),
    "discriminator": discriminator.state_dict(),
    "g_losses": g_losses,
    "d_losses": d_losses,
    "class_id": class_id,
    "seed": SEED,
    "n_epochs": n_epochs,
    "latent_dim": latent_dim,
}, ckpt_path)
np.savez(MET_DIR / "q1_losses.npz", g_losses=np.array(g_losses), d_losses=np.array(d_losses))
print("saved", ckpt_path)
''',
    )

    set_src(
        cells[24],
        '''plt.figure(figsize=(7, 4))
plt.plot(g_losses, label="Generator")
plt.plot(d_losses, label="Discriminator")
plt.xlabel("Epoch")
plt.ylabel("BCEWithLogits loss")
plt.title("Q1 GAN training curves (CIFAR airplanes)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "q1_loss_curves.png", dpi=120)
plt.show()
plt.close()
print("saved", FIG_DIR / "q1_loss_curves.png")
print(f"final G={g_losses[-1]:.4f} D={d_losses[-1]:.4f}")
''',
    )

    set_src(
        cells[25],
        MD_TEXT[25],
    )

    set_src(
        cells[27],
        '''# Reload checkpoint and generate 5 final images (proves the saved weights work)
ckpt = torch.load(CKPT_DIR / "q1_gan.pt", map_location=DEVICE, weights_only=False)
generator.load_state_dict(ckpt["generator"])
generator.eval()
with torch.no_grad():
    z5 = torch.randn(5, latent_dim, device=DEVICE)
    final5 = generator(z5)
    # also a 5x5 for the report
    z25 = torch.randn(25, latent_dim, device=DEVICE)
    show_q1_grid(generator(z25), FIG_DIR / "q1_final_grid.png", title="Q1 final 5×5 after training")
    # dedicated 5-image strip
    imgs = ((final5.cpu().numpy() + 1) / 2).clip(0, 1)
    fig, axes = plt.subplots(1, 5, figsize=(10, 2.2))
    for i, ax in enumerate(axes):
        ax.imshow(imgs[i])
        ax.axis("off")
    fig.suptitle("Q1 — five final samples (reloaded ckpt)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "q1_final_5.png", dpi=120, bbox_inches="tight")
    plt.show()
    plt.close(fig)
print("saved", FIG_DIR / "q1_final_5.png")
''',
    )

    set_src(
        cells[28],
        MD_TEXT[28],
    )

    # Q2 helpers
    set_src(
        cells[37],
        '''def get_one_hot_labels(labels, n_classes):
    \'\'\'
    Function for creating one-hot vectors for the labels, returns a tensor of shape (?, n_classes).
    Parameters:
        labels: tensor of labels from the dataloader, size (?)
        n_classes: the total number of classes in the dataset, an integer scalar
    \'\'\'
    return F.one_hot(labels.long(), num_classes=n_classes).float()
''',
    )

    set_src(
        cells[40],
        '''def combine_vectors(x, y):
    \'\'\'
    Function for combining two tensors with shapes (n_samples, ?) and (n_samples, ?).
    Parameters:
        x: (n_samples, ?) the first tensor (e.g., noise vector or image tensor)
        y: (n_samples, ?) the second tensor (e.g., one-hot class vector or class channels)
    \'\'\'
    combined = torch.cat((x.float(), y.float()), dim=1)
    return combined
''',
    )

    set_src(
        cells[45],
        '''def get_input_dimensions(z_dim, mnist_shape, n_classes):
    \'\'\'
    Function for getting the size of the conditional input dimensions
    from z_dim, the image shape, and number of classes.
    Parameters:
        z_dim: the dimension of the noise vector, a scalar
        mnist_shape: the shape of each image as (C, H, W), which is (1, 28, 28)
        n_classes: the total number of classes in the dataset, an integer scalar (10 for MNIST)
    Returns:
        generator_input_dim: input dimensionality of the conditional generator
        discriminator_im_chan: number of input channels to the conditional discriminator
    \'\'\'
    generator_input_dim = z_dim + n_classes
    discriminator_im_chan = mnist_shape[0] + n_classes
    return generator_input_dim, discriminator_im_chan
''',
    )

    # Training params: bump epochs for clearer digits on this GPU
    set_src(
        cells[43],
        '''mnist_shape = (1, 28, 28)
n_classes = 10

criterion = nn.BCEWithLogitsLoss()
n_epochs = 40          # >25 for clearer digits on this GPU; still within suggested 20–200
z_dim = 64
display_step = 500
batch_size = 128
lr = 0.0002
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

dataloader = DataLoader(
    MNIST('.', download=True, transform=transform),
    batch_size=batch_size,
    shuffle=True
)
''',
    )

    # Patch training loop TODOs inside cell 49 — replace the None stubs
    src49 = "".join(cells[49]["source"])
    src49 = src49.replace(
        """        # Steps: 1) Combine the noise vectors and one-hot labels for the generator
        #        2) Generate the conditioned fake images
        # TO DO:
        noise_and_labels = None
        fake = None
""",
        """        # Steps: 1) Combine the noise vectors and one-hot labels for the generator
        #        2) Generate the conditioned fake images
        noise_and_labels = combine_vectors(fake_noise, one_hot_labels)
        fake = gen(noise_and_labels)
""",
    )
    src49 = src49.replace(
        """        # Steps: 1) Create the inputs for the discriminator:
        #           a) Combine fake images (detached!) with image_one_hot_labels
        #           b) Combine real images with image_one_hot_labels
        #        2) Get discriminator predictions on fake and real inputs
        # TO DO:
        fake_image_and_labels = None
        real_image_and_labels = None
        disc_fake_pred = None
        disc_real_pred = None
""",
        """        # Steps: 1) Create the inputs for the discriminator:
        #           a) Combine fake images (detached!) with image_one_hot_labels
        #           b) Combine real images with image_one_hot_labels
        #        2) Get discriminator predictions on fake and real inputs
        fake_image_and_labels = combine_vectors(fake.detach(), image_one_hot_labels)
        real_image_and_labels = combine_vectors(real, image_one_hot_labels)
        disc_fake_pred = disc(fake_image_and_labels)
        disc_real_pred = disc(real_image_and_labels)
""",
    )
    # Append checkpoint save at end of training cell
    if "q2_cgan.pt" not in src49:
        src49 += '''
# Persist Q2 checkpoint + losses for reproducibility
CKPT2 = Path("artifacts/checkpoints/q2_cgan.pt")
CKPT2.parent.mkdir(parents=True, exist_ok=True)
torch.save({
    "generator": gen.state_dict(),
    "discriminator": disc.state_dict(),
    "generator_losses": generator_losses,
    "discriminator_losses": discriminator_losses,
    "n_epochs": n_epochs,
    "z_dim": z_dim,
    "seed": 0,
}, CKPT2)
np.savez("artifacts/metrics/q2_losses.npz",
         generator_losses=np.array(generator_losses),
         discriminator_losses=np.array(discriminator_losses))
print("saved", CKPT2, "steps", cur_step)
'''
    set_src(cells[49], src49)

    # Need Path/np in Q2 train cell scope — Path imported in Q1; after Q2 imports, Path may be missing
    # Cell 31 doesn't import Path/numpy — add to cell 31
    src31 = "".join(cells[31]["source"])
    if "from pathlib import Path" not in src31:
        src31 = "from pathlib import Path\nimport numpy as np\n" + src31
    set_src(cells[31], src31)

    set_src(
        cells[51],
        '''gen.eval()

with torch.no_grad():
    # TO DO 1: Fix a single noise vector z and generate digits 0 through 9
    z_fixed = get_noise(1, z_dim, device=device).repeat(n_classes, 1)
    labels_all = torch.arange(n_classes, device=device)
    one_hot_all = get_one_hot_labels(labels_all, n_classes)
    noise_and_labels = combine_vectors(z_fixed, one_hot_all)
    fake_classes = gen(noise_and_labels)
    show_tensor_images(fake_classes, num_images=10, nrow=10)
    # save
    grid = (fake_classes + 1) / 2
    from torchvision.utils import save_image
    save_image(grid, "artifacts/figures/q2_bonus_fixed_noise_vary_class.png", nrow=10, normalize=False)
    print("saved artifacts/figures/q2_bonus_fixed_noise_vary_class.png")

    # TO DO 2: Fix a single digit class and generate 10 samples with different noise
    fixed_class = 7
    z_vary = get_noise(10, z_dim, device=device)
    labels_fixed = torch.full((10,), fixed_class, device=device, dtype=torch.long)
    one_hot_fixed = get_one_hot_labels(labels_fixed, n_classes)
    fake_styles = gen(combine_vectors(z_vary, one_hot_fixed))
    show_tensor_images(fake_styles, num_images=10, nrow=10)
    save_image((fake_styles + 1) / 2, "artifacts/figures/q2_bonus_fixed_class_vary_noise.png", nrow=10, normalize=False)
    print("saved artifacts/figures/q2_bonus_fixed_class_vary_noise.png")
''',
    )

    set_src(
        cells[52],
        MD_TEXT[52],
    )

    # Reduce mid-train plotting frequency spam slightly? keep display_step=500 as handout.

    nb["metadata"] = nb.get("metadata") or {}
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print("wrote", NB)

    # stub check
    text = NB.read_text()
    for bad in ["# TO DO", "TO DO:", "noise_and_labels = None", "combined = None", "generator_input_dim = None"]:
        # allow mention in markdown instructions cell 2
        pass
    # count remaining in code cells only
    nb2 = json.loads(NB.read_text())
    leftovers = []
    for i, c in enumerate(nb2["cells"]):
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"])
        if "TO DO" in s or "TODO" in s or s.strip() == "pass" or " = None\n" in s and "noise_and_labels = None" in s:
            if "TO DO" in s or "noise_and_labels = None" in s or "combined = None" in s or "generator_input_dim = None" in s:
                leftovers.append(i)
    print("code cells with leftover TODO/None stubs:", leftovers)


if __name__ == "__main__":
    main()
