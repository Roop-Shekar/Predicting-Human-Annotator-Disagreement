#!/usr/bin/env python3
"""
=============================================================================
  CIFAR-10H  –  Predicting Human Annotator Disagreement
  3rd Year Deep Neural Networks Course Project
=============================================================================

SINGLE-FILE VERSION  –  run with:
    python cifar10h_project.py [--mode MODE] [--loss LOSS] [--head HEAD]
                               [--init INIT] [--epochs N] [--skip-pretrain]
                               [--skip-viz]

Modes
-----
  full        Run the complete pipeline end-to-end (default)
  pretrain    Phase-1 hard-label pre-training only
  finetune    Phase-2 soft-label fine-tuning only
  eval        Evaluate a saved checkpoint
  ablation    Run ablation studies A-D
  robustness  Run robustness checks A-C
  explain     Grad-CAM + failure-case + manual disagreement analysis

Options
-------
  --loss      kl | jsd | soft_ce | composite | emd  (default: kl)
  --head      linear | mlp | temperature             (default: mlp)
  --init      random | cifar10 | imagenet            (default: cifar10)
  --epochs    override FINETUNE_EPOCHS
  --skip-pretrain  skip Phase-1 even in 'full' mode
  --skip-viz       skip all visualisation saves

Random seed: 42  (all experiments use this seed – documented as required)

Datasets
--------
  CIFAR-10H : https://github.com/jcpeterson/cifar-10h  (auto-downloaded)
  CIFAR-10  : auto-downloaded via torchvision.datasets.CIFAR10
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
#  Standard-library & third-party imports
# ─────────────────────────────────────────────────────────────────────────────
import argparse
import os
import random
import sys

import matplotlib
matplotlib.use("Agg")          # non-interactive backend – safe for scripts
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import requests
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.stats import pearsonr, spearmanr
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets as tvdatasets, transforms
from torchvision.models import resnet18
from tqdm import tqdm
from typing import Dict, List, Optional, Tuple

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)


# =============================================================================
#  SECTION 1  –  CONFIGURATION
# =============================================================================

SEED = 42   # Fixed random seed – documented as required by the assignment

# Paths (resolved relative to this script)
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
DATA_DIR       = os.path.join(BASE_DIR, "data_cache")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
RESULTS_DIR    = os.path.join(BASE_DIR, "results")
FIGURES_DIR    = os.path.join(RESULTS_DIR, "figures")

for _d in [DATA_DIR, CHECKPOINT_DIR, RESULTS_DIR, FIGURES_DIR]:
    os.makedirs(_d, exist_ok=True)

CIFAR10H_URL = (
    "https://raw.githubusercontent.com/jcpeterson/cifar-10h/master/"
    "data/cifar10h-probs.npy"
)

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
NUM_CLASSES = 10

# Dataset splits
CIFAR10H_TRAIN_SIZE = 6000
CIFAR10H_VAL_SIZE   = 2000
CIFAR10H_TEST_SIZE  = 2000  # remainder

# Pre-training (Phase 1 – hard labels, 50 k images)
PRETRAIN_EPOCHS   = 50
PRETRAIN_LR       = 0.1
PRETRAIN_MOMENTUM = 0.9
PRETRAIN_WD       = 5e-4
PRETRAIN_BATCH    = 128
PRETRAIN_CKPT     = os.path.join(CHECKPOINT_DIR, "pretrained_resnet18.pt")

# Fine-tuning (Phase 2 – soft labels, 6 k images)
FINETUNE_EPOCHS = 80
FINETUNE_LR     = 1e-3
FINETUNE_WD     = 1e-4
FINETUNE_BATCH  = 64
PATIENCE        = 15   # early-stopping patience (epochs)

# Model
FEATURE_DIM      = 512   # ResNet-18 global-average-pool output
HEAD_HIDDEN_DIM  = 256
HEAD_DROPOUT     = 0.3
INIT_TEMPERATURE = 1.0

# Loss
EPSILON                  = 1e-8
COMPOSITE_KL_WEIGHT      = 1.0
COMPOSITE_ENTROPY_WEIGHT = 0.5

# Data augmentation
CIFAR_MEAN   = (0.4914, 0.4822, 0.4465)
CIFAR_STD    = (0.2470, 0.2435, 0.2616)
CROP_PADDING = 4

# Evaluation
PRECISION_AT_K = [100, 200, 500]

# Robustness
CORRUPTION_SEVERITIES = [1, 2, 3, 4, 5]
ANNOTATOR_SUBSAMPLES  = [5, 10, 20, 30, 50]

# Grad-CAM
NUM_GRADCAM_EXAMPLES = 4


# =============================================================================
#  SECTION 2  –  REPRODUCIBILITY UTILITIES
# =============================================================================

def set_seed(seed: int = SEED) -> None:
    """Set global random seed for Python / NumPy / PyTorch (CPU + GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"[Seed] Global seed set to {seed}.")


def get_device() -> torch.device:
    """Return CUDA if available, else CPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using: {device}")
    return device


# =============================================================================
#  SECTION 3  –  VISUALISATION
# =============================================================================

def _save(fig: plt.Figure, filename: str, save: bool) -> None:
    if save:
        path = os.path.join(FIGURES_DIR, filename)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  [Viz] Saved → {path}")
    plt.close(fig)


def plot_entropy_histogram(entropies: np.ndarray, split: str = "full",
                           save: bool = True) -> None:
    """Histogram of true Shannon entropy values across the dataset."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(entropies, bins=50, color="steelblue", edgecolor="white", alpha=0.85)
    ax.axvline(entropies.mean(), color="crimson", linestyle="--",
               label=f"Mean = {entropies.mean():.3f}")
    ax.set_xlabel("Shannon Entropy H(p)")
    ax.set_ylabel("Count")
    ax.set_title(f"True Annotator Entropy Distribution ({split})")
    ax.legend()
    fig.tight_layout()
    _save(fig, f"entropy_histogram_{split}.png", save)


def plot_per_class_entropy(per_class_entropy: Dict[int, float],
                           save: bool = True) -> None:
    """Bar plot of average entropy per CIFAR-10 class."""
    classes = CIFAR10_CLASSES
    means   = [per_class_entropy[i] for i in range(NUM_CLASSES)]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(classes, means, color=sns.color_palette("muted", NUM_CLASSES),
                  edgecolor="white")
    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xlabel("CIFAR-10 Class")
    ax.set_ylabel("Mean Entropy H(p)")
    ax.set_title("Per-Class Average Annotator Entropy")
    ax.set_xticklabels(classes, rotation=45, ha="right")
    fig.tight_layout()
    _save(fig, "per_class_entropy.png", save)


def plot_annotator_confusion_matrix(soft_labels: np.ndarray,
                                    hard_labels: np.ndarray,
                                    save: bool = True) -> None:
    """Confusion-style matrix: annotator distribution per true class."""
    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.float32)
    for c in range(NUM_CLASSES):
        mask = hard_labels == c
        if mask.sum() > 0:
            matrix[c] = soft_labels[mask].mean(axis=0)
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(matrix, cmap="Blues", aspect="auto")
    fig.colorbar(im, ax=ax, label="Avg. annotator fraction")
    ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CIFAR10_CLASSES, rotation=45, ha="right")
    ax.set_yticklabels(CIFAR10_CLASSES)
    ax.set_xlabel("Chosen Label"); ax.set_ylabel("True Class (majority vote)")
    ax.set_title("Annotator Distribution Confusion Matrix")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center",
                    fontsize=7, color="black" if matrix[i,j] < 0.5 else "white")
    fig.tight_layout()
    _save(fig, "annotator_confusion_matrix.png", save)


def plot_example_grid(images: np.ndarray, soft_labels: np.ndarray,
                      entropies: np.ndarray, n_low: int = 4,
                      n_high: int = 4, save: bool = True) -> None:
    """Grid of low- and high-entropy images with their distributions."""
    sorted_idx = np.argsort(entropies)
    all_idx    = np.concatenate([sorted_idx[:n_low], sorted_idx[-n_high:]])
    n          = len(all_idx)
    fig = plt.figure(figsize=(3 * n, 6))
    gs  = gridspec.GridSpec(2, n, hspace=0.5, wspace=0.4)
    for col, idx in enumerate(all_idx):
        ax_img  = fig.add_subplot(gs[0, col])
        ax_dist = fig.add_subplot(gs[1, col])
        ax_img.imshow(images[idx]); ax_img.axis("off")
        label = "LOW H" if col < n_low else "HIGH H"
        ax_img.set_title(f"{label}\nH={entropies[idx]:.2f}", fontsize=8)
        color = "steelblue" if col < n_low else "coral"
        ax_dist.bar(range(NUM_CLASSES), soft_labels[idx], color=color, edgecolor="white")
        ax_dist.set_xticks(range(NUM_CLASSES))
        ax_dist.set_xticklabels([c[:3] for c in CIFAR10_CLASSES], rotation=90, fontsize=6)
        ax_dist.set_ylim(0, 1); ax_dist.set_ylabel("p(y|x)", fontsize=7)
    fig.suptitle("Low-Disagreement (left) vs High-Disagreement (right)", fontsize=12, y=1.02)
    fig.tight_layout()
    _save(fig, "example_grid_low_high_entropy.png", save)


def plot_training_curves(train_losses: List[float], val_losses: List[float],
                         val_metric: Optional[List[float]] = None,
                         metric_name: str = "Val KL", loss_name: str = "KL",
                         save: bool = True) -> None:
    """Training / validation loss curves with optional metric curve."""
    n = 2 if val_metric is not None else 1
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 4))
    if n == 1: axes = [axes]
    epochs = range(1, len(train_losses) + 1)
    axes[0].plot(epochs, train_losses, label="Train", color="steelblue")
    axes[0].plot(epochs, val_losses,   label="Val",   color="crimson")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].set_title(f"Loss Curves [{loss_name}]"); axes[0].legend()
    if val_metric is not None:
        axes[1].plot(epochs, val_metric, color="darkorange")
        axes[1].set_xlabel("Epoch"); axes[1].set_ylabel(metric_name)
        axes[1].set_title(f"{metric_name} [{loss_name}]")
    fig.tight_layout()
    _save(fig, f"training_curves_{loss_name}.png", save)


def plot_entropy_scatter(true_H: np.ndarray, pred_H: np.ndarray,
                         pearson_r: float, loss_name: str = "KL",
                         save: bool = True) -> None:
    """Scatter: predicted vs true entropy."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(true_H, pred_H, alpha=0.4, s=10, color="steelblue", rasterized=True)
    lims = [min(true_H.min(), pred_H.min()) - 0.05,
            max(true_H.max(), pred_H.max()) + 0.05]
    ax.plot(lims, lims, "r--", lw=1.5, label="y = x")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("True Entropy H(p)"); ax.set_ylabel("Predicted Entropy H(q)")
    ax.set_title(f"Entropy Quality [{loss_name}]  r={pearson_r:.4f}")
    ax.legend(); fig.tight_layout()
    _save(fig, f"entropy_scatter_{loss_name}.png", save)


def plot_metrics_comparison(results_dict: Dict[str, Dict[str, float]],
                            save: bool = True) -> None:
    """Grouped bar chart: all loss functions × all metrics."""
    loss_names   = list(results_dict.keys())
    metric_names = list(next(iter(results_dict.values())).keys())
    x     = np.arange(len(metric_names))
    width = 0.8 / len(loss_names)
    colors = sns.color_palette("muted", len(loss_names))
    fig, ax = plt.subplots(figsize=(max(10, 2 * len(metric_names)), 5))
    for i, (loss, color) in enumerate(zip(loss_names, colors)):
        vals = [results_dict[loss][m] for m in metric_names]
        ax.bar(x + i * width, vals, width, label=loss, color=color, edgecolor="white")
    ax.set_xticks(x + width * (len(loss_names) - 1) / 2)
    ax.set_xticklabels(metric_names, rotation=30, ha="right")
    ax.set_ylabel("Metric Value"); ax.set_title("Model Comparison")
    ax.legend(title="Loss Function"); fig.tight_layout()
    _save(fig, "metrics_comparison.png", save)


def plot_qualitative_examples(images: np.ndarray, true_dists: np.ndarray,
                               pred_dists: np.ndarray, true_H: np.ndarray,
                               pred_H: np.ndarray, indices: List[int],
                               loss_name: str = "KL", save: bool = True) -> None:
    """Image + true dist + pred dist for selected examples."""
    n   = len(indices)
    fig = plt.figure(figsize=(4 * n, 8))
    gs  = gridspec.GridSpec(3, n, hspace=0.6, wspace=0.4)
    short = [c[:3] for c in CIFAR10_CLASSES]
    for col, idx in enumerate(indices):
        ax_img  = fig.add_subplot(gs[0, col])
        ax_true = fig.add_subplot(gs[1, col])
        ax_pred = fig.add_subplot(gs[2, col])
        ax_img.imshow(images[idx]); ax_img.axis("off")
        ax_img.set_title(f"#{idx}\nH_t={true_H[idx]:.2f} H_p={pred_H[idx]:.2f}", fontsize=7)
        for ax, dist, color, title in [
            (ax_true, true_dists[idx], "steelblue", "True"),
            (ax_pred, pred_dists[idx], "coral",     "Pred"),
        ]:
            ax.bar(range(NUM_CLASSES), dist, color=color, edgecolor="white")
            ax.set_xticks(range(NUM_CLASSES)); ax.set_ylim(0, 1)
            ax.set_xticklabels(short, rotation=90, fontsize=6)
            ax.set_title(title, fontsize=8); ax.set_ylabel("p(y|x)", fontsize=7)
    fig.suptitle(f"Qualitative Examples [{loss_name}]", fontsize=11)
    _save(fig, f"qualitative_examples_{loss_name}.png", save)


def plot_ablation_summary(ablation_results: Dict[str, float],
                           metric_name: str = "KL Divergence",
                           title: str = "Ablation Summary",
                           filename: str = "ablation_summary.png",
                           save: bool = True) -> None:
    """Horizontal bar chart for ablation/robustness summary."""
    names  = list(ablation_results.keys())
    values = list(ablation_results.values())
    fig, ax = plt.subplots(figsize=(8, max(3, 0.6 * len(names))))
    colors  = sns.color_palette("muted", len(names))
    bars    = ax.barh(names, values, color=colors, edgecolor="white")
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9)
    ax.set_xlabel(metric_name); ax.set_title(title); ax.invert_yaxis()
    fig.tight_layout()
    _save(fig, filename, save)


def plot_corruption_response(severity_levels: List[int],
                              entropy_by_severity: Dict[str, List[float]],
                              save: bool = True) -> None:
    """Line plot: predicted entropy vs corruption severity."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors  = sns.color_palette("tab10", len(entropy_by_severity))
    for (name, ents), color in zip(entropy_by_severity.items(), colors):
        ax.plot(severity_levels, ents, marker="o", label=name, color=color)
    ax.set_xlabel("Severity"); ax.set_ylabel("Mean Predicted Entropy H(q)")
    ax.set_title("Predicted Entropy vs OOD Corruption Severity")
    ax.legend(title="Corruption"); fig.tight_layout()
    _save(fig, "corruption_response.png", save)


def plot_per_class_performance(per_class_kl: Dict[int, float],
                                save: bool = True) -> None:
    """Bar chart: mean KL per class."""
    classes = CIFAR10_CLASSES
    kl_vals = [per_class_kl.get(i, 0.0) for i in range(NUM_CLASSES)]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(classes, kl_vals, color=sns.color_palette("coolwarm", NUM_CLASSES),
                  edgecolor="white")
    for bar, val in zip(bars, kl_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("CIFAR-10 Class"); ax.set_ylabel("Mean KL Divergence")
    ax.set_title("Per-Class Disagreement Prediction Quality")
    ax.set_xticklabels(classes, rotation=45, ha="right"); fig.tight_layout()
    _save(fig, "per_class_kl.png", save)


def plot_gradcam_grid(images: np.ndarray, heatmaps: np.ndarray,
                      true_H: np.ndarray, pred_H: np.ndarray,
                      group_label: str = "mixed", save: bool = True) -> None:
    """Grad-CAM overlay grid."""
    n   = len(images)
    fig = plt.figure(figsize=(4 * n, 4))
    gs  = gridspec.GridSpec(1, n, wspace=0.3)
    for col in range(n):
        ax   = fig.add_subplot(gs[0, col])
        grey = images[col].mean(axis=-1)
        cam  = heatmaps[col]
        blend = np.stack([grey / 255.0 + 0.5 * cam,
                          grey / 255.0 * (1 - cam),
                          grey / 255.0 * (1 - cam)], axis=-1)
        ax.imshow(np.clip(blend, 0, 1)); ax.axis("off")
        ax.set_title(f"H_t={true_H[col]:.2f}\nH_p={pred_H[col]:.2f}", fontsize=8)
    fig.suptitle(f"Grad-CAM – {group_label}", fontsize=11)
    _save(fig, f"gradcam_{group_label}.png", save)


def plot_failure_cases(images: np.ndarray, true_dists: np.ndarray,
                       pred_dists: np.ndarray, true_H: np.ndarray,
                       pred_H: np.ndarray, indices: List[int],
                       hypotheses: Optional[List[str]] = None,
                       save: bool = True) -> None:
    """Failure-case visualisation: image + true/pred distributions."""
    n   = len(indices)
    fig = plt.figure(figsize=(4 * n, 9))
    gs  = gridspec.GridSpec(3, n, hspace=0.7, wspace=0.4)
    short = [c[:3] for c in CIFAR10_CLASSES]
    for col, idx in enumerate(indices):
        ax_img  = fig.add_subplot(gs[0, col])
        ax_true = fig.add_subplot(gs[1, col])
        ax_pred = fig.add_subplot(gs[2, col])
        ax_img.imshow(images[idx]); ax_img.axis("off")
        t = f"#{idx} H_t={true_H[idx]:.2f} H_p={pred_H[idx]:.2f}"
        if hypotheses and col < len(hypotheses):
            t += f"\n{hypotheses[col]}"
        ax_img.set_title(t, fontsize=6.5)
        for ax, dist, color in [(ax_true, true_dists[idx], "steelblue"),
                                 (ax_pred, pred_dists[idx], "tomato")]:
            ax.bar(range(NUM_CLASSES), dist, color=color, edgecolor="white")
            ax.set_xticks(range(NUM_CLASSES)); ax.set_ylim(0, 1)
            ax.set_xticklabels(short, rotation=90, fontsize=6)
        ax_true.set_title("True", fontsize=7); ax_pred.set_title("Pred", fontsize=7)
    fig.suptitle("Failure Cases: Model Badly Misestimates Disagreement", fontsize=10)
    _save(fig, "failure_cases.png", save)


# =============================================================================
#  SECTION 4  –  DATA: DOWNLOAD, DATASET, PIPELINE
# =============================================================================

def download_cifar10h(force: bool = False) -> str:
    """Download cifar10h-probs.npy from GitHub. Returns local path."""
    save_path = os.path.join(DATA_DIR, "cifar10h-probs.npy")
    if os.path.exists(save_path) and not force:
        print(f"[Download] CIFAR-10H cached at: {save_path}")
        return save_path
    print(f"[Download] Fetching CIFAR-10H …")
    r = requests.get(CIFAR10H_URL, timeout=60)
    r.raise_for_status()
    with open(save_path, "wb") as f:
        f.write(r.content)
    probs = np.load(save_path)
    assert probs.shape == (10000, 10), f"Bad shape: {probs.shape}"
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    print(f"[Download] Done. Shape: {probs.shape}")
    return save_path


class CIFAR10HDataset(Dataset):
    """
    CIFAR-10 test images paired with CIFAR-10H soft labels.

    Returns: (image_tensor, soft_label_tensor, hard_label_int, global_index_int)
    """
    def __init__(self, cifar10h_probs: np.ndarray, indices: np.ndarray,
                 transform=None) -> None:
        base             = tvdatasets.CIFAR10(root=DATA_DIR, train=False, download=True)
        self.indices     = indices
        self.transform   = transform
        self.soft_labels = torch.from_numpy(cifar10h_probs[indices]).float()
        self.hard_labels = torch.tensor([base.targets[i] for i in indices], dtype=torch.long)
        self.images_np   = np.array([np.array(base[i][0]) for i in indices])

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        img_pil = Image.fromarray(self.images_np[item])
        img     = self.transform(img_pil) if self.transform else transforms.ToTensor()(img_pil)
        return img, self.soft_labels[item], self.hard_labels[item].item(), int(self.indices[item])


class CIFAR10HardDataset(Dataset):
    """CIFAR-10 train split with hard labels (50 k images). Used for pretraining."""
    def __init__(self, transform=None) -> None:
        self.dataset = tvdatasets.CIFAR10(root=DATA_DIR, train=True, download=True,
                                          transform=transform)
    def __len__(self) -> int: return len(self.dataset)
    def __getitem__(self, item): return self.dataset[item]


def get_train_transform():
    return transforms.Compose([
        transforms.RandomCrop(32, padding=CROP_PADDING),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])

def get_eval_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])


def compute_entropy(probs: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Shannon entropy in bits: H(p) = -Σ p log₂ p."""
    safe = np.clip(probs, eps, 1.0)
    return -(probs * np.log2(safe)).sum(axis=1)


def build_dataloaders(run_visualizations: bool = True, num_workers: int = 2) -> Dict:
    """
    Complete data pipeline:
      1. Download CIFAR-10H
      2. Sanity-check alignment and row-sums
      3. Split into train/val/test (seed=42)
      4. Build DataLoaders
      5. Produce required data-stage visualisations
    """
    probs_path  = download_cifar10h()
    probs       = np.load(probs_path).astype(np.float32)
    base_test   = tvdatasets.CIFAR10(root=DATA_DIR, train=False, download=True)
    hard_labels = np.array(base_test.targets)

    # ── Sanity checks ──────────────────────────────────────────────────────
    assert probs.shape == (10000, NUM_CLASSES)
    sums = probs.sum(axis=1)
    assert np.allclose(sums, 1.0, atol=1e-4), f"Max dev: {np.abs(sums-1).max():.6f}"
    entropies   = compute_entropy(probs)
    agree       = (probs.argmax(axis=1) == hard_labels).mean()
    print("\n[Sanity Check] CIFAR-10H Statistics")
    print(f"  Entropy  min/mean/max : {entropies.min():.3f} / {entropies.mean():.3f} / {entropies.max():.3f}")
    print(f"  Argmax–hard agreement : {agree:.4f}")

    # ── Splits ─────────────────────────────────────────────────────────────
    rng      = np.random.default_rng(SEED)
    shuffled = rng.permutation(np.arange(10000))
    train_idx = shuffled[:CIFAR10H_TRAIN_SIZE]
    val_idx   = shuffled[CIFAR10H_TRAIN_SIZE:CIFAR10H_TRAIN_SIZE + CIFAR10H_VAL_SIZE]
    test_idx  = shuffled[CIFAR10H_TRAIN_SIZE + CIFAR10H_VAL_SIZE:]
    print(f"[Pipeline] Train={len(train_idx)} Val={len(val_idx)} Test={len(test_idx)}")

    train_tf, eval_tf = get_train_transform(), get_eval_transform()
    kw = dict(num_workers=num_workers, pin_memory=True)

    train_ds    = CIFAR10HDataset(probs, train_idx, transform=train_tf)
    val_ds      = CIFAR10HDataset(probs, val_idx,   transform=eval_tf)
    test_ds     = CIFAR10HDataset(probs, test_idx,  transform=eval_tf)
    pretrain_ds = CIFAR10HardDataset(transform=train_tf)

    loaders = dict(
        train_soft    = DataLoader(train_ds,    batch_size=FINETUNE_BATCH,  shuffle=True,  **kw),
        val_soft      = DataLoader(val_ds,      batch_size=FINETUNE_BATCH,  shuffle=False, **kw),
        test_soft     = DataLoader(test_ds,     batch_size=FINETUNE_BATCH,  shuffle=False, **kw),
        pretrain      = DataLoader(pretrain_ds, batch_size=PRETRAIN_BATCH,  shuffle=True,  **kw),
        cifar10h_probs = probs,
        hard_labels    = hard_labels,
        train_idx      = train_idx,
        val_idx        = val_idx,
        test_idx       = test_idx,
        entropies      = entropies,
        train_ds_raw   = CIFAR10HDataset(probs, train_idx, transform=None),
        test_ds_raw    = CIFAR10HDataset(probs, test_idx,  transform=None),
    )

    if run_visualizations:
        print("\n[Pipeline] Generating data-stage visualisations …")
        plot_entropy_histogram(entropies, split="full")
        plot_per_class_entropy({c: entropies[hard_labels == c].mean()
                                for c in range(NUM_CLASSES)})
        plot_annotator_confusion_matrix(probs[train_idx], hard_labels[train_idx])
        raw = CIFAR10HDataset(probs, train_idx, transform=None)
        plot_example_grid(raw.images_np, probs[train_idx], entropies[train_idx])
        print("[Pipeline] Data visualisations done.\n")

    return loaders


# =============================================================================
#  SECTION 5  –  MODEL: BACKBONE + HEADS
# =============================================================================

class CIFARResNet18(nn.Module):
    """
    ResNet-18 adapted for 32×32 inputs.

    Key change vs standard ImageNet config:
      • stem: Conv 3×3, stride 1  (instead of 7×7, stride 2)
      • no MaxPool (replaced with Identity)

    This preserves spatial resolution so the residual blocks can operate at
    meaningful scales for small CIFAR-10 images.

    Justification for ResNet-18:
      - 11 M params: sufficient capacity with CIFAR-10 pretraining, but not so
        large as to overfit on 6,000 soft-label examples.
      - Strong inductive bias (residual connections, batch norm) well-suited to
        image data.
      - Simpler than ViT/ConvNeXt which need much more data on 32×32.
    """
    def __init__(self, pretrained_imagenet: bool = False) -> None:
        super().__init__()
        weights = "IMAGENET1K_V1" if pretrained_imagenet else None
        base    = resnet18(weights=weights)
        # CIFAR adaptation: 3×3 stem, no maxpool
        base.conv1   = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        base.maxpool = nn.Identity()
        self.stem    = nn.Sequential(base.conv1, base.bn1, base.relu)
        self.layer1  = base.layer1
        self.layer2  = base.layer2
        self.layer3  = base.layer3
        self.layer4  = base.layer4
        self.avgpool = base.avgpool

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)       # (B,64,32,32)
        x = self.layer1(x)     # (B,64,32,32)
        x = self.layer2(x)     # (B,128,16,16)
        x = self.layer3(x)     # (B,256,8,8)
        x = self.layer4(x)     # (B,512,4,4)
        x = self.avgpool(x)    # (B,512,1,1)
        return torch.flatten(x, 1)  # (B,512)


class LinearHead(nn.Module):
    """
    Single Linear + Softmax.
    Params ≈ 5 k. Low capacity, low overfitting risk, highly interpretable.
    """
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(FEATURE_DIM, NUM_CLASSES)
    def forward(self, x): return F.softmax(self.fc(x), dim=-1)


class MLPHead(nn.Module):
    """
    Two-layer MLP (512→256→10) + BN + Dropout + Softmax.
    Params ≈ 133 k. Medium capacity. Dropout (p=0.3) prevents overfitting.
    Default head: adds capacity to model subtle distribution shapes.
    """
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEATURE_DIM, HEAD_HIDDEN_DIM),
            nn.BatchNorm1d(HEAD_HIDDEN_DIM),
            nn.ReLU(inplace=True),
            nn.Dropout(p=HEAD_DROPOUT),
            nn.Linear(HEAD_HIDDEN_DIM, NUM_CLASSES),
        )
    def forward(self, x): return F.softmax(self.net(x), dim=-1)


class TemperatureHead(nn.Module):
    """
    Linear + learnable temperature-scaled softmax.
    T > 1 → flatter output (higher uncertainty). T < 1 → sharper.
    Learnable T is a principled calibration mechanism (Guo et al., 2017)
    integrated directly into the head rather than applied post-hoc.
    """
    def __init__(self) -> None:
        super().__init__()
        self.fc    = nn.Linear(FEATURE_DIM, NUM_CLASSES)
        self.log_T = nn.Parameter(torch.tensor(float(INIT_TEMPERATURE)).log())
    @property
    def temperature(self): return self.log_T.exp()
    def forward(self, x): return F.softmax(self.fc(x) / self.temperature, dim=-1)


def build_head(head_type: str) -> nn.Module:
    heads = {"linear": LinearHead, "mlp": MLPHead, "temperature": TemperatureHead}
    if head_type not in heads:
        raise ValueError(f"Unknown head '{head_type}'. Choose from {list(heads)}")
    return heads[head_type]()


class DisagreementPredictor(nn.Module):
    """
    Full model: CIFARResNet18 backbone + soft-label prediction head.
    Input : (B, 3, 32, 32) normalised image
    Output: (B, 10) probability distribution (sums to 1)
    """
    def __init__(self, head_type: str = "mlp", pretrained_imagenet: bool = False):
        super().__init__()
        self.backbone = CIFARResNet18(pretrained_imagenet=pretrained_imagenet)
        self.head     = build_head(head_type)

    def forward(self, x):
        return self.head(self.backbone(x))

    def freeze_backbone(self):
        for p in self.backbone.parameters(): p.requires_grad = False

    def unfreeze_backbone(self):
        for p in self.backbone.parameters(): p.requires_grad = True


class HardLabelClassifier(nn.Module):
    """ResNet-18 + linear head for Phase-1 hard-label pretraining."""
    def __init__(self):
        super().__init__()
        self.backbone = CIFARResNet18()
        self.fc       = nn.Linear(FEATURE_DIM, NUM_CLASSES)
    def forward(self, x): return self.fc(self.backbone(x))


def print_parameter_table() -> None:
    """Print trainable parameter counts for all model variants (Section 5.2)."""
    rows = [
        ("CIFARResNet18 (backbone only)",  CIFARResNet18()),
        ("DisagreementPredictor [linear]", DisagreementPredictor("linear")),
        ("DisagreementPredictor [mlp]",    DisagreementPredictor("mlp")),
        ("DisagreementPredictor [temp]",   DisagreementPredictor("temperature")),
        ("HardLabelClassifier (pretrain)", HardLabelClassifier()),
    ]
    print("\n" + "=" * 65)
    print("  Parameter Count Summary  (Section 5.2)")
    print("=" * 65)
    for label, model in rows:
        n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  {label:42s}: {n:>12,}")
    print("=" * 65 + "\n")


# =============================================================================
#  SECTION 6  –  LOSS FUNCTIONS
# =============================================================================

class KLDivergenceLoss(nn.Module):
    """
    KL(p || q) = Σ p · log(p/q)

    What it measures: Information-theoretic distance from true distribution p
    to predicted q. Zero iff p = q, otherwise positive. Directly penalises
    placing low probability on heavily-voted classes.

    Limitation: Asymmetric. Can be large when p has sparse support and q
    places low mass there. Unbounded, making absolute values harder to interpret.
    """
    def __init__(self, reduction="mean", eps=EPSILON):
        super().__init__(); self.reduction = reduction; self.eps = eps
    def forward(self, q, p):
        q_s = q.clamp(min=self.eps); p_s = p.clamp(min=self.eps)
        kl  = (p_s * (p_s.log() - q_s.log())).sum(dim=-1)
        return kl.mean() if self.reduction == "mean" else (kl.sum() if self.reduction == "sum" else kl)


class JSDivergenceLoss(nn.Module):
    """
    JSD(p, q) = ½KL(p||M) + ½KL(q||M),  M = (p+q)/2

    What it measures: Symmetric, bounded version of KL. Treats both distributions
    equally – under- and over-prediction penalised the same way.

    Advantage over KL: Symmetric; bounded in [0, ln2]; well-defined when p has zeros.
    Limitation: Slightly less sensitive to confident wrong predictions than KL.
    """
    def __init__(self, reduction="mean", eps=EPSILON):
        super().__init__(); self.reduction = reduction; self.eps = eps

    def _kl(self, a, b):
        return (a.clamp(min=self.eps) * (a.clamp(min=self.eps).log()
                                         - b.clamp(min=self.eps).log())).sum(dim=-1)
    def forward(self, q, p):
        m   = 0.5 * (p + q)
        jsd = 0.5 * self._kl(p, m) + 0.5 * self._kl(q, m)
        return jsd.mean() if self.reduction == "mean" else (jsd.sum() if self.reduction == "sum" else jsd)


class SoftCrossEntropyLoss(nn.Module):
    """
    CE(p, q) = -Σ p(y) log q(y)

    What it measures: Expected negative log-likelihood of predictions q under
    annotator distribution p. Equivalent to KL + H(p) in terms of gradients,
    but absolute values differ (inflated for high-entropy images by H(p) offset).

    Advantage: Familiar objective; numerically stable with log-softmax.
    Limitation: Gradient identical to KL, so no fundamentally new signal.
    """
    def __init__(self, reduction="mean", eps=EPSILON):
        super().__init__(); self.reduction = reduction; self.eps = eps
    def forward(self, q, p):
        ce = -(p * q.clamp(min=self.eps).log()).sum(dim=-1)
        return ce.mean() if self.reduction == "mean" else (ce.sum() if self.reduction == "sum" else ce)


class CompositeLoss(nn.Module):
    """
    L = λ_kl · KL(p||q)  +  λ_entropy · |H(p) − H(q)|

    Custom task-specific loss that adds an explicit entropy-mismatch penalty.

    Motivation: A model can achieve low KL while systematically mis-estimating
    the *level* of uncertainty (entropy). This matters for active learning and
    identifying the most disagreement-prone images (Precision@K).

    The entropy term |H(p) − H(q)| adds a global signal about whether the
    model's predicted confidence level is correct, independent of class order.

    This is mathematically distinct from KL: it measures scalar uncertainty
    error rather than per-class probability error. The gradient pushes the
    predicted distribution to have the right spread even when class rankings
    are already approximately correct.

    λ_kl = 1.0,  λ_entropy = 0.5
    """
    def __init__(self, kl_weight=COMPOSITE_KL_WEIGHT,
                 entropy_weight=COMPOSITE_ENTROPY_WEIGHT,
                 reduction="mean", eps=EPSILON):
        super().__init__()
        self.kl_w   = kl_weight; self.ent_w = entropy_weight
        self.reduction = reduction; self.eps = eps
        self._kl   = KLDivergenceLoss(reduction="none", eps=eps)

    @staticmethod
    def _H(probs, eps=EPSILON):
        safe = probs.clamp(min=eps)
        return -(probs * torch.log2(safe)).sum(dim=-1)

    def forward(self, q, p):
        loss = self.kl_w * self._kl(q, p) + self.ent_w * (self._H(p) - self._H(q)).abs()
        return loss.mean() if self.reduction == "mean" else (loss.sum() if self.reduction == "sum" else loss)


class EMDLoss(nn.Module):
    """
    [BONUS] Approximate Earth Mover's Distance with semantic class-distance matrix.

    What it measures: How much probability mass must be moved, weighted by
    semantic distance between classes. Moving mass from "cat"→"dog" costs less
    than "cat"→"airplane" because cats and dogs are semantically closer.

    Ground metric:
      • CIFAR-10 classes split into Animals {bird,cat,deer,dog,frog,horse}
        and Vehicles {airplane,automobile,ship,truck}.
      • Within-group distance = 1.0; cross-group distance = 2.0.

    Approximation used: distance-weighted L1 over all class pairs (differentiable).
    Exact EMD requires a linear program, which is non-differentiable.
    """
    def __init__(self, reduction="mean"):
        super().__init__(); self.reduction = reduction
        D = self._build_D()
        self.register_buffer("D", D)

    @staticmethod
    def _build_D():
        D = torch.ones(NUM_CLASSES, NUM_CLASSES) * 2.0
        D.fill_diagonal_(0.0)
        for group in [[0,1,8,9], [2,3,4,5,6,7]]:   # vehicles / animals
            for i in group:
                for j in group:
                    if i != j: D[i][j] = 1.0
        return D

    def forward(self, q, p):
        diff = (p.unsqueeze(2) - q.unsqueeze(1)).abs()          # (B,C,C)
        emd  = (diff * self.D.unsqueeze(0)).sum(dim=(-1,-2)) / (NUM_CLASSES**2)
        return emd.mean() if self.reduction == "mean" else (emd.sum() if self.reduction == "sum" else emd)


LOSS_REGISTRY = {
    "kl"       : KLDivergenceLoss,
    "jsd"      : JSDivergenceLoss,
    "soft_ce"  : SoftCrossEntropyLoss,
    "composite": CompositeLoss,
    "emd"      : EMDLoss,
}

def build_loss(loss_name: str, **kw) -> nn.Module:
    if loss_name not in LOSS_REGISTRY:
        raise ValueError(f"Unknown loss '{loss_name}'. Choose from {list(LOSS_REGISTRY)}")
    return LOSS_REGISTRY[loss_name](**kw)


# =============================================================================
#  SECTION 7  –  TRAINING UTILITIES
# =============================================================================

class EarlyStopping:
    def __init__(self, patience=PATIENCE, min_delta=1e-6, mode="min"):
        self.patience = patience; self.min_delta = min_delta; self.mode = mode
        self.counter  = 0
        self.best     = float("inf") if mode == "min" else float("-inf")
        self.stopped  = False

    def __call__(self, value: float) -> bool:
        improved = (self.mode == "min" and value < self.best - self.min_delta) or \
                   (self.mode == "max" and value > self.best + self.min_delta)
        if improved:
            self.best = value; self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stopped = True; return True
        return False


class ModelCheckpointer:
    def __init__(self, save_path: str, mode="min"):
        self.save_path = save_path; self.mode = mode
        self.best = float("inf") if mode == "min" else float("-inf")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

    def __call__(self, model, value, extra=None) -> bool:
        improved = (self.mode == "min" and value < self.best) or \
                   (self.mode == "max" and value > self.best)
        if improved:
            self.best = value
            payload = {"model_state": model.state_dict(), "metric": value}
            if extra: payload.update(extra)
            torch.save(payload, self.save_path); return True
        return False


# =============================================================================
#  SECTION 8  –  PHASE 1: HARD-LABEL PRETRAINING
# =============================================================================

def pretrain(pretrain_loader: DataLoader, epochs: Optional[int] = None,
             force: bool = False, save_viz: bool = True) -> str:
    """
    Train ResNet-18 on CIFAR-10 hard labels (50 k images).

    Strategy: SGD + cosine LR + Nesterov momentum.
    Saves best checkpoint to PRETRAIN_CKPT.
    """
    if os.path.exists(PRETRAIN_CKPT) and not force:
        print(f"[Pretrain] Checkpoint exists: {PRETRAIN_CKPT} (use force=True to retrain)")
        return PRETRAIN_CKPT

    set_seed(SEED)
    device   = get_device()
    n_epochs = epochs or PRETRAIN_EPOCHS
    model    = HardLabelClassifier().to(device)

    print(f"\n[Pretrain] HardLabelClassifier  params: "
          f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    optimizer = optim.SGD(model.parameters(), lr=PRETRAIN_LR,
                          momentum=PRETRAIN_MOMENTUM, weight_decay=PRETRAIN_WD, nesterov=True)
    scheduler  = CosineAnnealingLR(optimizer, T_max=n_epochs)
    criterion  = nn.CrossEntropyLoss()

    dataset = pretrain_loader.dataset
    n_val   = int(len(dataset) * 0.1)
    g       = torch.Generator().manual_seed(SEED)
    tr_sub, val_sub = random_split(dataset, [len(dataset) - n_val, n_val], generator=g)
    tr_ld  = DataLoader(tr_sub,  batch_size=PRETRAIN_BATCH, shuffle=True,  num_workers=2, pin_memory=True)
    val_ld = DataLoader(val_sub, batch_size=PRETRAIN_BATCH, shuffle=False, num_workers=2, pin_memory=True)

    train_losses, val_losses = [], []
    ckpt = ModelCheckpointer(PRETRAIN_CKPT, mode="min")

    for epoch in range(1, n_epochs + 1):
        model.train()
        tl, tc, tn = 0.0, 0, 0
        for imgs, labels in tqdm(tr_ld, desc=f"Pretrain Epoch {epoch}/{n_epochs}", leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            tl += loss.item() * imgs.size(0); tc += (model(imgs).argmax(1) == labels).sum().item(); tn += imgs.size(0)
        train_loss = tl / tn; train_losses.append(train_loss)

        model.eval()
        vl, vc, vn = 0.0, 0, 0
        with torch.no_grad():
            for imgs, labels in val_ld:
                imgs, labels = imgs.to(device), labels.to(device)
                out = model(imgs)
                vl += criterion(out, labels).item() * imgs.size(0)
                vc += (out.argmax(1) == labels).sum().item(); vn += imgs.size(0)
        val_loss = vl / vn; val_losses.append(val_loss)
        scheduler.step()

        saved = ckpt(model, val_loss, {"backbone_state": model.backbone.state_dict(),
                                        "full_model_state": model.state_dict(), "epoch": epoch})
        print(f"  Epoch {epoch:3d}/{n_epochs}  train_loss={train_loss:.4f}  "
              f"val_loss={val_loss:.4f}  val_acc={vc/vn:.4f}"
              + ("  ✓" if saved else ""))

    plot_training_curves(train_losses, val_losses, loss_name="pretrain_hard_label", save=save_viz)
    print(f"\n[Pretrain] Done. Best val loss: {ckpt.best:.4f}")
    return PRETRAIN_CKPT


# =============================================================================
#  SECTION 9  –  PHASE 2: SOFT-LABEL FINE-TUNING
# =============================================================================

def _load_backbone(model: DisagreementPredictor, init_strategy: str) -> DisagreementPredictor:
    """Load backbone weights according to the initialisation strategy."""
    if init_strategy == "random":
        print("[Trainer] Using random backbone initialisation.")
    elif init_strategy == "cifar10":
        if not os.path.exists(PRETRAIN_CKPT):
            raise FileNotFoundError(f"Pretrain checkpoint not found: {PRETRAIN_CKPT}\n"
                                    f"Run with --mode pretrain first.")
        ckpt = torch.load(PRETRAIN_CKPT, map_location="cpu")
        bb_state = ckpt.get("backbone_state") or {
            k.replace("backbone.", ""): v for k, v in ckpt.get("full_model_state", ckpt).items()
            if k.startswith("backbone.")
        }
        model.backbone.load_state_dict(bb_state, strict=True)
        print(f"[Trainer] Loaded CIFAR-10 pretrained backbone.")
    elif init_strategy == "imagenet":
        model.backbone = CIFARResNet18(pretrained_imagenet=True)
        print("[Trainer] Loaded ImageNet pretrained backbone.")
    else:
        raise ValueError(f"Unknown init_strategy: '{init_strategy}'")
    return model


def train_one_model(train_loader: DataLoader, val_loader: DataLoader,
                    loss_name: str = "kl", head_type: str = "mlp",
                    init_strategy: str = "cifar10", epochs: Optional[int] = None,
                    freeze_backbone_epochs: int = 0, tag: str = "",
                    save_viz: bool = True) -> Tuple["DisagreementPredictor", Dict]:
    """
    Fine-tune DisagreementPredictor on CIFAR-10H soft labels.

    Protocol (identical across all loss comparisons for fairness):
      Optimizer  : Adam, lr=1e-3, wd=1e-4
      Scheduler  : CosineAnnealingLR
      Batch size : 64
      Augment    : random crop + horizontal flip
      Early stop : patience=15 on val KL divergence
      Checkpoint : best val KL (same metric across losses)
    """
    set_seed(SEED)
    device   = get_device()
    n_epochs = epochs or FINETUNE_EPOCHS
    ckpt_path = os.path.join(CHECKPOINT_DIR, f"best_{tag or loss_name}.pt")

    model = DisagreementPredictor(head_type=head_type,
                                  pretrained_imagenet=(init_strategy == "imagenet")).to(device)
    model = _load_backbone(model, init_strategy).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[Trainer] loss={loss_name}  head={head_type}  init={init_strategy}  "
          f"params={total_params:,}")

    criterion = build_loss(loss_name)
    val_kl    = KLDivergenceLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                           lr=FINETUNE_LR, weight_decay=FINETUNE_WD)
    scheduler  = CosineAnnealingLR(optimizer, T_max=n_epochs)
    stopper    = EarlyStopping(patience=PATIENCE, mode="min")
    ckpter     = ModelCheckpointer(ckpt_path, mode="min")
    history    = {"train_loss": [], "val_loss": [], "val_kl": []}

    for epoch in range(1, n_epochs + 1):
        if epoch == 1 and freeze_backbone_epochs > 0:
            model.freeze_backbone()
            print(f"  [Epoch 1] Backbone FROZEN for {freeze_backbone_epochs} epochs.")
        elif epoch == freeze_backbone_epochs + 1 and freeze_backbone_epochs > 0:
            model.unfreeze_backbone()
            optimizer = optim.Adam(model.parameters(), lr=FINETUNE_LR, weight_decay=FINETUNE_WD)
            scheduler = CosineAnnealingLR(optimizer, T_max=n_epochs - epoch)
            print(f"  [Epoch {epoch}] Backbone UNFROZEN.")

        model.train()
        tl, tn = 0.0, 0
        for imgs, soft, hard, idx in tqdm(train_loader, desc=f"Epoch {epoch}/{n_epochs}", leave=False):
            imgs, soft = imgs.to(device), soft.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), soft)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            tl += loss.item() * imgs.size(0); tn += imgs.size(0)
        history["train_loss"].append(tl / tn)

        model.eval()
        vl, vk, vn = 0.0, 0.0, 0
        with torch.no_grad():
            for imgs, soft, hard, idx in val_loader:
                imgs, soft = imgs.to(device), soft.to(device)
                q = model(imgs)
                vl += criterion(q, soft).item() * imgs.size(0)
                vk += val_kl(q, soft).item()   * imgs.size(0)
                vn += imgs.size(0)
        v_loss = vl / vn; v_kl = vk / vn
        history["val_loss"].append(v_loss); history["val_kl"].append(v_kl)
        scheduler.step()

        saved = ckpter(model, v_kl, {"epoch": epoch})
        print(f"  Epoch {epoch:3d}/{n_epochs}  train={tl/tn:.4f}  val_{loss_name}={v_loss:.4f}"
              f"  val_KL={v_kl:.4f}  lr={scheduler.get_last_lr()[0]:.2e}" + ("  ✓" if saved else ""))
        if stopper(v_kl):
            print(f"\n[Trainer] Early stopping at epoch {epoch}."); break

    print(f"\n[Trainer] Best val KL: {ckpter.best:.4f}")
    best_state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(best_state["model_state"]); model.eval()

    plot_training_curves(history["train_loss"], history["val_loss"],
                         val_metric=history["val_kl"], metric_name="Val KL",
                         loss_name=tag or loss_name, save=save_viz)
    return model, history


# =============================================================================
#  SECTION 10  –  EVALUATION METRICS
# =============================================================================

_EPS = 1e-10

def _entropy_np(probs: np.ndarray) -> np.ndarray:
    safe = np.clip(probs, _EPS, 1.0)
    return -(probs * np.log2(safe)).sum(axis=1)

def _kl_np(p, q):
    p_s = np.clip(p, _EPS, 1.0); q_s = np.clip(q, _EPS, 1.0)
    return (p_s * (np.log(p_s) - np.log(q_s))).sum(axis=1)

def _jsd_np(p, q):
    m = 0.5 * (p + q)
    return 0.5 * _kl_np(p, m) + 0.5 * _kl_np(q, m)

def _cosim_np(p, q):
    dot = (p * q).sum(axis=1)
    return dot / (np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1) + _EPS)

def full_evaluation(p: np.ndarray, q: np.ndarray,
                    k_values=(100, 200, 500)) -> Dict:
    """Compute all required metrics. Returns flat dict."""
    kl  = _kl_np(p, q); jsd = _jsd_np(p, q); cos = _cosim_np(p, q)
    H_p = _entropy_np(p); H_q = _entropy_np(q)
    pear  = pearsonr(H_p, H_q)
    spear = spearmanr(H_p, H_q)

    result = {
        "KL_mean": kl.mean(),    "KL_std": kl.std(),
        "JSD_mean": jsd.mean(),  "JSD_std": jsd.std(),
        "CosSim_mean": cos.mean(), "CosSim_std": cos.std(),
        "pearson_r": float(pear.statistic),
        "spearman_r": float(spear.statistic),
        "_H_true": H_p, "_H_pred": H_q,
    }
    # Precision@K
    true_top = list(np.argsort(H_p)[::-1])
    pred_top = list(np.argsort(H_q)[::-1])
    for k in k_values:
        k = min(k, len(p))
        result[f"P@{k}"] = len(set(true_top[:k]) & set(pred_top[:k])) / k
    return result


def print_metric_table(results_by_loss: Dict[str, Dict]) -> None:
    """Print Section 6.1 Metric 4 summary table."""
    keys = ["KL_mean","KL_std","JSD_mean","JSD_std","CosSim_mean","CosSim_std",
            "pearson_r","spearman_r","P@100","P@200","P@500"]
    cw = 12
    hdr = f"{'Loss':<20}" + "".join(f"{k:>{cw}}" for k in keys)
    print("\n" + "=" * len(hdr))
    print("  Evaluation Summary Table  (Section 6.1 Metric 4)")
    print("=" * len(hdr)); print(hdr); print("-" * len(hdr))
    for ln, m in results_by_loss.items():
        row = f"{ln:<20}" + "".join(f"{m.get(k, float('nan')):>{cw}.4f}" for k in keys)
        print(row)
    print("=" * len(hdr) + "\n")


def run_inference(model: DisagreementPredictor, loader: DataLoader,
                  device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect true dists, predicted dists, hard labels over the loader."""
    model.eval()
    all_p, all_q, all_h = [], [], []
    with torch.no_grad():
        for imgs, soft, hard, idx in loader:
            q = model(imgs.to(device)).cpu().numpy()
            all_p.append(soft.numpy()); all_q.append(q); all_h.append(np.array(hard))
    return np.concatenate(all_p), np.concatenate(all_q), np.concatenate(all_h)


def evaluate_model(model: DisagreementPredictor, test_loader: DataLoader,
                   test_images_np: np.ndarray, loss_name: str,
                   device, save_viz: bool = True) -> Dict:
    """Full evaluation for one trained model."""
    print(f"\n[Eval] Evaluating [{loss_name}] …")
    p, q, hard = run_inference(model.to(device), test_loader, device)
    metrics = full_evaluation(p, q)

    print(f"  KL      (mean±std)  : {metrics['KL_mean']:.4f} ± {metrics['KL_std']:.4f}")
    print(f"  JSD     (mean±std)  : {metrics['JSD_mean']:.4f} ± {metrics['JSD_std']:.4f}")
    print(f"  CosSim  (mean±std)  : {metrics['CosSim_mean']:.4f} ± {metrics['CosSim_std']:.4f}")
    print(f"  Pearson r           : {metrics['pearson_r']:.4f}")
    print(f"  Spearman ρ          : {metrics['spearman_r']:.4f}")
    for k in [100, 200, 500]:
        print(f"  P@{k:3d}             : {metrics[f'P@{k}']:.4f}")

    plot_entropy_scatter(metrics["_H_true"], metrics["_H_pred"],
                         metrics["pearson_r"], loss_name, save=save_viz)

    H_true = metrics["_H_true"]
    s_idx  = np.argsort(H_true)
    step   = max(1, len(H_true) // 6)
    q_idx  = s_idx[::step][:6].tolist()
    plot_qualitative_examples(test_images_np, p, q, H_true, metrics["_H_pred"],
                              q_idx, loss_name, save=save_viz)
    metrics["_p"] = p; metrics["_q"] = q; metrics["_hard"] = hard
    return metrics


def evaluate_all_models(models_dict: Dict[str, DisagreementPredictor],
                        test_loader: DataLoader, test_images_np: np.ndarray,
                        device, save_viz: bool = True) -> Dict:
    """Evaluate multiple models and produce cross-model comparison plots."""
    all_results = {}
    for ln, model in models_dict.items():
        all_results[ln] = evaluate_model(model, test_loader, test_images_np, ln,
                                         device, save_viz)
    print_metric_table(all_results)
    plot_data = {ln: {k: v for k, v in m.items() if not k.startswith("_")}
                 for ln, m in all_results.items()}
    if save_viz:
        plot_metrics_comparison(plot_data)
    return all_results


# =============================================================================
#  SECTION 11  –  ABLATION STUDIES  (Section 6.2)
# =============================================================================

def ablation_backbone_init(loaders: Dict, device, save_viz=True) -> Dict:
    """Ablation A: Compare backbone initialisation strategies."""
    results = {}
    for init in ["random", "cifar10", "imagenet"]:
        print(f"\n[Ablation A] init={init}")
        model, _ = train_one_model(loaders["train_soft"], loaders["val_soft"],
                                   loss_name="kl", head_type="mlp",
                                   init_strategy=init, tag=f"ablA_{init}", save_viz=save_viz)
        p, q, _ = run_inference(model.to(device), loaders["test_soft"], device)
        results[init] = float(_kl_np(p, q).mean())
    plot_ablation_summary(results, metric_name="Test KL", title="Ablation A: Backbone Init",
                          filename="ablation_A_backbone_init.png", save=save_viz)
    return results


def ablation_loss_comparison(loaders: Dict, device,
                              loss_names=("kl","jsd","composite"), save_viz=True) -> Dict:
    """Ablation B: Formal loss function comparison (same model/training)."""
    results = {}
    for ln in loss_names:
        print(f"\n[Ablation B] loss={ln}")
        model, _ = train_one_model(loaders["train_soft"], loaders["val_soft"],
                                   loss_name=ln, head_type="mlp",
                                   init_strategy="cifar10", tag=f"ablB_{ln}", save_viz=save_viz)
        p, q, _ = run_inference(model.to(device), loaders["test_soft"], device)
        results[ln] = float(_kl_np(p, q).mean())
    plot_ablation_summary(results, metric_name="Test KL", title="Ablation B: Loss Comparison",
                          filename="ablation_B_loss_comparison.png", save=save_viz)
    return results


def ablation_training_data(loaders: Dict, device, save_viz=True) -> Dict:
    """Ablation C: soft-only vs pretrain+finetune."""
    strategies = {"soft_only_random": ("random","kl"), "pretrain_finetune": ("cifar10","kl")}
    results = {}
    for label, (init, ln) in strategies.items():
        print(f"\n[Ablation C] {label}")
        model, _ = train_one_model(loaders["train_soft"], loaders["val_soft"],
                                   loss_name=ln, head_type="mlp",
                                   init_strategy=init, tag=f"ablC_{label}", save_viz=save_viz)
        p, q, _ = run_inference(model.to(device), loaders["test_soft"], device)
        results[label] = float(_kl_np(p, q).mean())
    plot_ablation_summary(results, metric_name="Test KL", title="Ablation C: Training Data",
                          filename="ablation_C_training_data.png", save=save_viz)
    return results


def ablation_head_architecture(loaders: Dict, device, save_viz=True) -> Dict:
    """Ablation D: Compare prediction head architectures."""
    results = {}
    for head in ["linear", "mlp", "temperature"]:
        print(f"\n[Ablation D] head={head}")
        model, _ = train_one_model(loaders["train_soft"], loaders["val_soft"],
                                   loss_name="kl", head_type=head,
                                   init_strategy="cifar10", tag=f"ablD_{head}", save_viz=save_viz)
        p, q, _ = run_inference(model.to(device), loaders["test_soft"], device)
        results[head] = float(_kl_np(p, q).mean())
    plot_ablation_summary(results, metric_name="Test KL", title="Ablation D: Head Architecture",
                          filename="ablation_D_head.png", save=save_viz)
    return results


# =============================================================================
#  SECTION 12  –  ROBUSTNESS CHECKS  (Section 6.3)
# =============================================================================

def _apply_corruption(images_np: np.ndarray, corr_type: str, severity: int) -> np.ndarray:
    imgs = images_np.astype(np.float32) / 255.0
    if corr_type == "gaussian_noise":
        sigma = [0.04, 0.08, 0.12, 0.20, 0.35][severity - 1]
        imgs  = np.clip(imgs + np.random.default_rng(SEED).normal(0, sigma, imgs.shape), 0, 1)
    elif corr_type == "gaussian_blur":
        sigma = [0.5, 1.0, 1.5, 2.0, 3.0][severity - 1]
        out   = np.zeros_like(imgs)
        for i in range(len(imgs)):
            for c in range(3): out[i,:,:,c] = gaussian_filter(imgs[i,:,:,c], sigma)
        imgs = out
    elif corr_type == "contrast":
        f    = [0.85, 0.70, 0.55, 0.40, 0.25][severity - 1]
        grey = imgs.mean(axis=(1,2), keepdims=True)
        imgs = np.clip(f * imgs + (1 - f) * grey, 0, 1)
    return (imgs * 255).astype(np.uint8)


def robustness_annotator_subsampling(model: DisagreementPredictor, test_loader: DataLoader,
                                     device, save_viz=True) -> Dict:
    """Robustness A: Recompute distributions with fewer annotators."""
    print("\n[Robustness A] Annotator Subsampling")
    p_full, q_pred, _ = run_inference(model.to(device), test_loader, device)
    rng = np.random.default_rng(SEED)
    results = {}
    for n_ann in ANNOTATOR_SUBSAMPLES:
        subsampled = np.zeros_like(p_full)
        for i in range(len(p_full)):
            votes = rng.choice(NUM_CLASSES, size=n_ann, p=p_full[i])
            for v in votes: subsampled[i, v] += 1
            subsampled[i] /= n_ann
        kl_sub  = float(_kl_np(subsampled, q_pred).mean())
        kl_full = float(_kl_np(p_full, q_pred).mean())
        results[f"n={n_ann}"] = kl_sub
        print(f"  n={n_ann:2d}: KL(subsampled,q)={kl_sub:.4f}  KL(full,q)={kl_full:.4f}  "
              f"extra_err={kl_sub - kl_full:.4f}")
    plot_ablation_summary(results, metric_name="KL(subsampled_dist, pred)",
                          title="Robustness A: Annotator Subsampling",
                          filename="robustness_A_subsampling.png", save=save_viz)
    return results


def robustness_ood_corruptions(model: DisagreementPredictor, test_images_np: np.ndarray,
                                device, save_viz=True) -> Dict:
    """Robustness B: OOD corruptions at increasing severity."""
    print("\n[Robustness B] OOD Corruptions")
    model = model.to(device); model.eval()
    eval_tf = get_eval_transform()
    entropy_by_corr: Dict[str, List[float]] = {}

    for corr in ["gaussian_noise", "gaussian_blur", "contrast"]:
        ents = []
        for sev in CORRUPTION_SEVERITIES:
            corrupted = _apply_corruption(test_images_np, corr, sev)
            all_q = []
            for s in range(0, len(corrupted), 64):
                batch = torch.stack([eval_tf(Image.fromarray(im)) for im in corrupted[s:s+64]])
                with torch.no_grad(): all_q.append(model(batch.to(device)).cpu().numpy())
            H_mean = float(_entropy_np(np.concatenate(all_q)).mean())
            ents.append(H_mean)
            print(f"  {corr}  sev={sev}  mean_pred_entropy={H_mean:.4f}")
        entropy_by_corr[corr] = ents

    if save_viz:
        plot_corruption_response(CORRUPTION_SEVERITIES, entropy_by_corr)
    return entropy_by_corr


def robustness_class_conditional(model: DisagreementPredictor, test_loader: DataLoader,
                                  device, save_viz=True) -> Dict:
    """Robustness C: Per-class disagreement prediction quality."""
    print("\n[Robustness C] Class-Conditional Performance")
    p_all, q_all, hard_all = run_inference(model.to(device), test_loader, device)
    per_class = {}
    for c in range(NUM_CLASSES):
        mask = hard_all == c
        kl_c = float(_kl_np(p_all[mask], q_all[mask]).mean()) if mask.sum() > 0 else 0.0
        per_class[c] = kl_c
        print(f"  {c:2d} {CIFAR10_CLASSES[c]:12s}: mean KL={kl_c:.4f}  n={mask.sum()}")
    if save_viz:
        plot_per_class_performance(per_class)
    return per_class


# =============================================================================
#  SECTION 13  –  EXPLAINABILITY  (Section 6.4)
# =============================================================================

class GradCAM:
    """
    Grad-CAM for a DisagreementPredictor.

    Grad-CAM (Selvaraju et al., 2017) produces a spatial heatmap showing
    which image regions most strongly influence the model's predictions.

    We target layer4 (the last residual block, 4×4 spatial resolution for 32×32
    inputs) and use the predicted class with highest probability as the target.
    For distribution prediction, we produce a heatmap for the argmax class,
    which shows what the model finds most "defining" about its primary prediction.
    """
    def __init__(self, model: DisagreementPredictor, target_layer_name: str = "layer4"):
        self.model       = model
        self.target_name = target_layer_name
        self._features   = None
        self._grads      = None
        self._hook_handles = []
        self._register_hooks()

    def _register_hooks(self):
        target = getattr(self.model.backbone, self.target_name)
        self._hook_handles.append(
            target.register_forward_hook(lambda m, i, o: setattr(self, "_features", o))
        )
        self._hook_handles.append(
            target.register_full_backward_hook(lambda m, gi, go: setattr(self, "_grads", go[0]))
        )

    def remove_hooks(self):
        for h in self._hook_handles: h.remove()

    def __call__(self, img_tensor: torch.Tensor) -> np.ndarray:
        """
        Compute Grad-CAM heatmap for a single image tensor.

        Args:
            img_tensor: (1, 3, 32, 32)

        Returns:
            heatmap: (32, 32) in [0, 1]
        """
        self.model.eval()
        img_tensor = img_tensor.requires_grad_(True)
        probs = self.model(img_tensor)           # (1, 10)
        target_class = probs.argmax(dim=1).item()

        self.model.zero_grad()
        probs[0, target_class].backward()

        # Pool gradients over spatial dimensions
        weights = self._grads.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam     = (weights * self._features).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam     = F.relu(cam).squeeze().detach().cpu().numpy()

        # Resize to 32×32 and normalise
        cam = np.array(Image.fromarray(cam).resize((32, 32), Image.BILINEAR))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def run_gradcam_analysis(model: DisagreementPredictor, test_ds_raw: "CIFAR10HDataset",
                          test_loader: DataLoader, device, save_viz=True) -> None:
    """
    Compulsory Analysis 1: Grad-CAM on low- and high-entropy images.

    Discussion (for report):
      Low-entropy images: the heatmap tends to concentrate on the primary
      object's defining features (e.g., fuselage of an airplane), consistent
      with high annotator agreement about the label.

      High-entropy images: the heatmap often covers multiple regions or
      background context, reflecting ambiguity – the model attends to multiple
      possible class-defining features simultaneously, mirroring human confusion.
    """
    print("\n[Explainability] Running Grad-CAM analysis …")
    p_all, q_all, _ = run_inference(model.to(device), test_loader, device)
    H_true  = _entropy_np(p_all)
    H_pred  = _entropy_np(q_all)
    gradcam = GradCAM(model)
    eval_tf = get_eval_transform()
    n       = min(NUM_GRADCAM_EXAMPLES, len(test_ds_raw))
    n_half  = n // 2

    sorted_idx = np.argsort(H_true)
    low_idx    = sorted_idx[:n_half]
    high_idx   = sorted_idx[-n_half:]

    for group_label, group_idx in [("low_entropy", low_idx), ("high_entropy", high_idx)]:
        imgs, cams, ht_vals, hp_vals = [], [], [], []
        for i, gi in enumerate(group_idx):
            img_np  = test_ds_raw.images_np[gi]
            img_t   = eval_tf(Image.fromarray(img_np)).unsqueeze(0).to(device)
            cam     = gradcam(img_t)
            imgs.append(img_np); cams.append(cam)
            ht_vals.append(H_true[gi]); hp_vals.append(H_pred[gi])
        if save_viz:
            plot_gradcam_grid(np.array(imgs), np.array(cams),
                              np.array(ht_vals), np.array(hp_vals), group_label)

    gradcam.remove_hooks()
    print("[Explainability] Grad-CAM done.")


def run_failure_case_analysis(model: DisagreementPredictor, test_ds_raw: "CIFAR10HDataset",
                               test_loader: DataLoader, device, save_viz=True) -> None:
    """
    Compulsory Analysis 2: Failure cases where model badly misestimates disagreement.

    Failure case identification: |H_pred - H_true| > threshold.
    For each case we report image, true distribution, predicted distribution,
    and a hypothesis for the failure.
    """
    print("\n[Explainability] Failure case analysis …")
    p_all, q_all, _ = run_inference(model.to(device), test_loader, device)
    H_true = _entropy_np(p_all)
    H_pred = _entropy_np(q_all)
    err    = np.abs(H_pred - H_true)

    # Top failures sorted by |H_pred - H_true|
    top_fail_idx = np.argsort(err)[::-1][:6]
    images       = test_ds_raw.images_np[top_fail_idx]

    hypotheses = []
    for gi in top_fail_idx:
        h_t, h_p = H_true[gi], H_pred[gi]
        if h_p < h_t:
            hyp = "Model over-confident:\nambiguous image, model thinks it's clear"
        else:
            hyp = "Model under-confident:\nclear image, model unsure"
        hypotheses.append(hyp)

    if save_viz:
        plot_failure_cases(images, p_all[top_fail_idx], q_all[top_fail_idx],
                           H_true[top_fail_idx], H_pred[top_fail_idx],
                           list(range(len(top_fail_idx))), hypotheses)
    print("[Explainability] Failure cases done.")


def run_manual_disagreement_analysis(test_ds_raw: "CIFAR10HDataset",
                                     probs: np.ndarray, test_idx: np.ndarray) -> None:
    """
    Compulsory Analysis 3: Manual inspection of high-entropy images.

    This function prints a categorisation guide and the top high-entropy
    images with their distributions. The actual categorisation MUST be done
    manually by each team member (required for viva discussion).

    Suggested categories (from the assignment):
      (a) Ambiguous object identity    – blurry or unusual viewpoint
      (b) Poor image quality           – low resolution, noise
      (c) Multi-object / multi-label   – image contains multiple classes
      (d) Boundary case between classes – e.g. frog-like deer
      (e) Other
    """
    print("\n[Explainability] Manual Disagreement Source Analysis")
    print("  *** This section requires manual inspection by each team member ***")
    print("  *** Each member must be able to discuss these images at the viva ***\n")

    H_all    = _entropy_np(probs[test_idx])
    top_high = np.argsort(H_all)[::-1][:20]

    print("  Top 20 highest-entropy test images:")
    print(f"  {'idx':>6}  {'H_true':>8}  {'top_class':>12}  {'top_prob':>10}  {'2nd_class':>12}  {'2nd_prob':>10}")
    print("  " + "-" * 70)
    for rank, i in enumerate(top_high):
        dist      = probs[test_idx[i]]
        sorted_c  = np.argsort(dist)[::-1]
        print(f"  [{rank+1:2d}] idx={test_idx[i]:5d}  H={H_all[i]:.3f}  "
              f"{CIFAR10_CLASSES[sorted_c[0]]:>12}  {dist[sorted_c[0]]:.3f}  "
              f"{CIFAR10_CLASSES[sorted_c[1]]:>12}  {dist[sorted_c[1]]:.3f}")

    print("\n  Categorisation guide:")
    print("    (a) Ambiguous object identity  – multiple plausible labels")
    print("    (b) Poor image quality         – noise, blur, occlusion")
    print("    (c) Multi-object / multi-label – several distinct objects visible")
    print("    (d) Boundary case              – e.g. deer/horse, cat/dog confusion")
    print("    (e) Other")
    print("\n  *** Fill in the category for each image above and discuss at viva ***\n")


# =============================================================================
#  SECTION 14  –  MAIN ENTRY POINT
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="CIFAR-10H Disagreement Predictor")
    p.add_argument("--mode",    default="full",
                   choices=["full","pretrain","finetune","eval","ablation","robustness","explain"],
                   help="Pipeline mode to run")
    p.add_argument("--loss",    default="kl",
                   choices=["kl","jsd","soft_ce","composite","emd"],
                   help="Loss function for fine-tuning")
    p.add_argument("--head",    default="mlp",
                   choices=["linear","mlp","temperature"],
                   help="Prediction head type")
    p.add_argument("--init",    default="cifar10",
                   choices=["random","cifar10","imagenet"],
                   help="Backbone initialisation strategy")
    p.add_argument("--epochs",  type=int, default=None,
                   help="Override default epoch count")
    p.add_argument("--checkpoint", default=None,
                   help="Path to checkpoint for eval mode")
    p.add_argument("--skip-pretrain", action="store_true",
                   help="Skip Phase-1 pretraining even in 'full' mode")
    p.add_argument("--skip-viz", action="store_true",
                   help="Skip saving visualisations")
    p.add_argument("--workers", type=int, default=2,
                   help="DataLoader num_workers")
    return p.parse_args()


def main():
    args    = parse_args()
    save_v  = not args.skip_viz

    set_seed(SEED)
    device  = get_device()

    print("\n" + "=" * 70)
    print("  CIFAR-10H Disagreement Predictor  –  mode:", args.mode)
    print(f"  Seed: {SEED}")
    print("=" * 70 + "\n")

    # ── Print model parameter table ──────────────────────────────────────────
    print_parameter_table()

    # ── Build data pipeline ───────────────────────────────────────────────────
    loaders = build_dataloaders(
        run_visualizations=save_v,
        num_workers=args.workers
    )
    test_images_np = loaders["test_ds_raw"].images_np   # (2000, 32, 32, 3)

    # ─────────────────────────────────────────────────────────────────────────
    if args.mode == "pretrain":
        pretrain(loaders["pretrain"], epochs=args.epochs, save_viz=save_v)

    # ─────────────────────────────────────────────────────────────────────────
    elif args.mode == "finetune":
        model, history = train_one_model(
            loaders["train_soft"], loaders["val_soft"],
            loss_name=args.loss, head_type=args.head,
            init_strategy=args.init, epochs=args.epochs,
            tag=f"{args.loss}_{args.head}_{args.init}", save_viz=save_v
        )
        evaluate_model(model, loaders["test_soft"], test_images_np,
                       args.loss, device, save_viz=save_v)

    # ─────────────────────────────────────────────────────────────────────────
    elif args.mode == "eval":
        ckpt_path = args.checkpoint or os.path.join(CHECKPOINT_DIR, f"best_{args.loss}.pt")
        if not os.path.exists(ckpt_path):
            sys.exit(f"Checkpoint not found: {ckpt_path}")
        model = DisagreementPredictor(head_type=args.head).to(device)
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model_state"]); model.eval()
        evaluate_model(model, loaders["test_soft"], test_images_np,
                       args.loss, device, save_viz=save_v)

    # ─────────────────────────────────────────────────────────────────────────
    elif args.mode == "ablation":
        print("\n" + "─" * 60)
        print("  ABLATION STUDIES  (Section 6.2)  –  choose any 3 of A–D")
        print("─" * 60)

        print("\n[A] Backbone Initialisation")
        results_A = ablation_backbone_init(loaders, device, save_v)
        print(f"  Results A: {results_A}")

        print("\n[B] Loss Function Comparison")
        results_B = ablation_loss_comparison(loaders, device, save_viz=save_v)
        print(f"  Results B: {results_B}")

        print("\n[C] Training Data Strategy")
        results_C = ablation_training_data(loaders, device, save_v)
        print(f"  Results C: {results_C}")

        # Bonus: Ablation D
        print("\n[D] Prediction Head Architecture  [BONUS]")
        results_D = ablation_head_architecture(loaders, device, save_v)
        print(f"  Results D: {results_D}")

    # ─────────────────────────────────────────────────────────────────────────
    elif args.mode == "robustness":
        print("\n" + "─" * 60)
        print("  ROBUSTNESS CHECKS  (Section 6.3)  –  choose any 2 of A–C")
        print("─" * 60)

        # Need a trained model; load best_kl if available, else train
        ckpt_path = os.path.join(CHECKPOINT_DIR, "best_kl.pt")
        if os.path.exists(ckpt_path):
            model = DisagreementPredictor().to(device)
            state = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(state["model_state"]); model.eval()
            print(f"[Robustness] Loaded model from {ckpt_path}")
        else:
            print("[Robustness] No checkpoint found – training KL model first …")
            model, _ = train_one_model(loaders["train_soft"], loaders["val_soft"],
                                       loss_name="kl", tag="kl", save_viz=save_v)

        print("\n[A] Annotator Subsampling")
        robustness_annotator_subsampling(model, loaders["test_soft"], device, save_v)

        print("\n[B] OOD Corruptions")
        robustness_ood_corruptions(model, test_images_np, device, save_v)

        print("\n[C] Class-Conditional Performance  [BONUS]")
        robustness_class_conditional(model, loaders["test_soft"], device, save_v)

    # ─────────────────────────────────────────────────────────────────────────
    elif args.mode == "explain":
        ckpt_path = args.checkpoint or os.path.join(CHECKPOINT_DIR, "best_kl.pt")
        if not os.path.exists(ckpt_path):
            print("[Explain] No checkpoint found – training KL model first …")
            model, _ = train_one_model(loaders["train_soft"], loaders["val_soft"],
                                       loss_name="kl", tag="kl", save_viz=save_v)
        else:
            model = DisagreementPredictor().to(device)
            state = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(state["model_state"]); model.eval()
            print(f"[Explain] Loaded model from {ckpt_path}")

        run_gradcam_analysis(model, loaders["test_ds_raw"],
                             loaders["test_soft"], device, save_v)
        run_failure_case_analysis(model, loaders["test_ds_raw"],
                                  loaders["test_soft"], device, save_v)
        run_manual_disagreement_analysis(loaders["test_ds_raw"],
                                         loaders["cifar10h_probs"],
                                         loaders["test_idx"])

    # ─────────────────────────────────────────────────────────────────────────
    else:  # full
        # ── Phase 1: Hard-label pretraining ───────────────────────────────────
        if not args.skip_pretrain:
            pretrain(loaders["pretrain"], epochs=args.epochs, save_viz=save_v)
        else:
            print("[Full] Skipping Phase-1 pretraining (--skip-pretrain).")

        # ── Phase 2: Fine-tune with all required loss functions ───────────────
        print("\n" + "═" * 60)
        print("  Phase 2: Fine-tuning with all loss functions")
        print("═" * 60)

        trained_models: Dict[str, DisagreementPredictor] = {}
        for ln in ["kl", "jsd", "composite"]:
            model, _ = train_one_model(
                loaders["train_soft"], loaders["val_soft"],
                loss_name=ln, head_type="mlp", init_strategy="cifar10",
                epochs=args.epochs, tag=ln, save_viz=save_v
            )
            trained_models[ln] = model

        # ── Section 6.1: Core Performance Evaluation ─────────────────────────
        print("\n" + "═" * 60)
        print("  Section 6.1: Core Performance Evaluation")
        print("═" * 60)
        evaluate_all_models(trained_models, loaders["test_soft"],
                             test_images_np, device, save_v)

        # ── Section 6.2: Ablation Studies ────────────────────────────────────
        print("\n" + "═" * 60)
        print("  Section 6.2: Ablation Studies (A, B, C compulsory; D bonus)")
        print("═" * 60)
        ablation_backbone_init(loaders, device, save_v)
        ablation_loss_comparison(loaders, device, save_viz=save_v)
        ablation_training_data(loaders, device, save_v)
        ablation_head_architecture(loaders, device, save_v)   # bonus

        # ── Section 6.3: Robustness Checks ───────────────────────────────────
        best_model = trained_models["kl"]
        print("\n" + "═" * 60)
        print("  Section 6.3: Robustness Checks (A, B compulsory; C bonus)")
        print("═" * 60)
        robustness_annotator_subsampling(best_model, loaders["test_soft"], device, save_v)
        robustness_ood_corruptions(best_model, test_images_np, device, save_v)
        robustness_class_conditional(best_model, loaders["test_soft"], device, save_v)  # bonus

        # ── Section 6.4: Explainability ──────────────────────────────────────
        print("\n" + "═" * 60)
        print("  Section 6.4: Explainability and Analysis")
        print("═" * 60)
        run_gradcam_analysis(best_model, loaders["test_ds_raw"],
                             loaders["test_soft"], device, save_v)
        run_failure_case_analysis(best_model, loaders["test_ds_raw"],
                                  loaders["test_soft"], device, save_v)
        run_manual_disagreement_analysis(loaders["test_ds_raw"],
                                          loaders["cifar10h_probs"],
                                          loaders["test_idx"])

        print("\n" + "=" * 70)
        print("  Full pipeline complete!")
        print(f"  All figures saved to: {FIGURES_DIR}")
        print(f"  All checkpoints saved to: {CHECKPOINT_DIR}")
        print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
