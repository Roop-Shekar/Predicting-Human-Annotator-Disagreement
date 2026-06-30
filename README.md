# CIFAR-10H — Predicting Human Annotator Disagreement

3rd Year Deep Neural Networks Course Project
Seed used everywhere: `42`

---

## Overview

Most image classifiers are trained to give one answer — "this is a cat." But what if the image is genuinely confusing? If 60% of people say cat, 25% say dog, and the rest say deer, that disagreement carries real information, and this project tries to predict it.

The model takes a CIFAR-10 image and outputs a probability distribution over all 10 classes — not a single label, but a prediction of how a crowd of human annotators would vote on that image. CIFAR-10H provides exactly that: each of the 10,000 test images was labeled by around 50 different people, giving the real disagreement pattern to learn from.

Quick example of what the output looks like:

```
Standard classifier  →  "cat"
Our model            →  [cat: 0.60, dog: 0.25, deer: 0.10, horse: 0.05, ...]
```

---

## Folder layout

When you run the script it creates everything it needs automatically, so you don't have to set up any folders manually.

```
cifar10h-project/
├── cifar10h_project.py    ← the only file you need to run
├── README.md
├── data_cache/            ← datasets download here automatically
├── checkpoints/           ← model weights saved here
└── results/
    └── figures/           ← all plots saved here
```

---

## Setup

Tested on Python 3.8+. A GPU helps a lot for training but the code runs on CPU too, just slower.

```bash
pip install torch torchvision matplotlib numpy scipy seaborn requests tqdm pillow
```

Open the project folder in VS Code, pick the Python interpreter from the bottom bar, open the terminal and run the script.

---

## How to run it

```bash
python cifar10h_project.py
```

That's the default full pipeline — pretraining on CIFAR-10 hard labels, then fine-tuning on CIFAR-10H soft labels, then evaluation, ablations, robustness checks, and explainability all in one go.

If you want to run just one part:

```bash
# only do the pretraining phase
python cifar10h_project.py --mode pretrain

# fine-tune with a specific loss
python cifar10h_project.py --mode finetune --loss composite

# run ablation experiments
python cifar10h_project.py --mode ablation

# robustness checks
python cifar10h_project.py --mode robustness

# grad-cam + failure analysis
python cifar10h_project.py --mode explain

# evaluate a saved checkpoint
python cifar10h_project.py --mode eval --checkpoint checkpoints/best_kl.pt

# quick smoke test (skips pretraining, no plots saved)
python cifar10h_project.py --skip-pretrain --skip-viz --epochs 5
```

---

## All the CLI flags

| Flag | Default | What it does |
|---|---|---|
| `--mode` | `full` | Which part of the pipeline to run |
| `--loss` | `kl` | Loss function: `kl`, `jsd`, `soft_ce`, `composite`, `emd` |
| `--head` | `mlp` | Prediction head: `linear`, `mlp`, `temperature` |
| `--init` | `cifar10` | Backbone init: `random`, `cifar10`, `imagenet` |
| `--epochs` | default per phase | Override the epoch count |
| `--checkpoint` | auto | Checkpoint path for eval/explain modes |
| `--skip-pretrain` | off | Skip phase 1 even in full mode |
| `--skip-viz` | off | Don't save any figures |
| `--workers` | `2` | DataLoader workers |

---

## The data

**CIFAR-10H** is the main dataset. It reuses the 10,000 CIFAR-10 test images but instead of one label per image it has the full voting record from ~50 annotators. Each image comes with a 10-dimensional probability vector — that's what the model trains and evaluates against.

**CIFAR-10** (the 50,000 training images with hard labels) is used only for phase 1 pretraining. Hard labels are not treated as soft-label targets.

Both datasets download automatically the first time the script runs. No manual downloading needed.

Split used for CIFAR-10H (seed = 42):

| Split | Size |
|---|---|
| Train | 6,000 |
| Val | 2,000 |
| Test | 2,000 |

---

## Model

### Backbone

ResNet-18 modified for CIFAR's 32×32 images. The standard ResNet-18 was designed for 224×224 ImageNet images — using it as-is on 32×32 inputs destroys spatial resolution in the very first layer. The fix is replacing the 7×7 stride-2 conv with a 3×3 stride-1 conv and removing the max-pool. Output is a 512-dim feature vector.

### Prediction heads

Three options, selectable via `--head`:

**linear** — one linear layer followed by softmax. Fewest parameters (~5K on top of backbone), most interpretable, but limited capacity.

**mlp** *(used by default)* — two linear layers with batch norm, ReLU, and dropout (p=0.3) in between, then softmax. Adds ~133K parameters. Dropout helps prevent overfitting on just 6,000 training examples.

**temperature** — linear layer with a learnable temperature parameter that scales the logits before softmax. Temperature > 1 makes the output flatter (more uncertain), < 1 makes it sharper. Useful for calibration.

### Parameter counts

The script prints this table at startup:

| Variant | Approx. params |
|---|---|
| Backbone only | ~11M |
| + linear head | ~11M |
| + mlp head | ~11.1M |
| + temperature head | ~11M |
| Hard-label classifier (phase 1) | ~11M |

---

## Training

### Phase 1 — pretraining on hard labels

Phase 1 trains a standard classifier on the full 50K CIFAR-10 training set. The goal is to get a solid backbone before fine-tuning on soft labels.

| Setting | Value |
|---|---|
| Optimizer | SGD with Nesterov momentum |
| LR | 0.1 |
| Momentum | 0.9 |
| Weight decay | 5e-4 |
| Batch size | 128 |
| Epochs | 50 |
| Scheduler | Cosine annealing |

The checkpoint gets saved to `checkpoints/pretrained_resnet18.pt`. On subsequent runs the script detects it and skips phase 1 automatically.

### Phase 2 — fine-tuning on soft labels

Phase 2 loads the pretrained backbone, attaches the prediction head, and trains on the 6,000 CIFAR-10H training examples using soft-label targets.

| Setting | Value |
|---|---|
| Optimizer | Adam |
| LR | 1e-3 |
| Weight decay | 1e-4 |
| Batch size | 64 |
| Epochs | 80 |
| Scheduler | Cosine annealing |
| Early stopping | patience = 15 epochs on val KL |
| Gradient clipping | max norm 5.0 |
| Augmentation | random crop (pad=4), random horizontal flip |

All settings above are kept identical across every loss function comparison so the results are fair.

---

## Loss functions

### KL Divergence (primary baseline)
```
KL(p || q) = Σ p(y) · log( p(y) / q(y) )
```
Standard information-theoretic distance between the true distribution p and predicted q. Asymmetric — penalises placing low probability on classes that many annotators chose.

### Jensen-Shannon Divergence
```
JSD(p, q) = 0.5 · KL(p||M) + 0.5 · KL(q||M),   M = (p+q)/2
```
Symmetric version of KL — punishes under- and over-prediction equally. Bounded between 0 and ln(2).

### Soft Cross-Entropy
```
CE(p, q) = −Σ p(y) · log q(y)
```
Same gradient as KL but the absolute loss values are higher for high-entropy images (by H(p)). Familiar to use but adds no fundamentally new signal over KL.

### Composite loss (custom)
```
L = 1.0 · KL(p||q)  +  0.5 · |H(p) − H(q)|
```
KL already penalises wrong class rankings, but a model can have low KL while still badly misjudging *how uncertain* the image is. The second term explicitly penalises entropy mismatch — if the true distribution has entropy 2.1 and the prediction has entropy 0.4, that gap gets penalised independently of which classes were ranked. This matters directly for Precision@K, where images need to be correctly ranked by disagreement level.

### EMD / Wasserstein (bonus)
Differentiable approximation of Earth Mover's Distance with a semantic class-distance matrix (vehicle classes closer to each other, animal classes closer to each other). Exact EMD is not differentiable so a distance-weighted L1 approximation is used instead.

---

## Evaluation metrics

| Metric | What it tells us |
|---|---|
| KL divergence (mean ± std) | Primary distribution matching quality |
| JSD (mean ± std) | Symmetric bounded alternative |
| Cosine similarity (mean ± std) | Whether predicted and true vectors point in the same direction |
| Pearson r | Linear correlation between predicted and true entropy values |
| Spearman ρ | Rank-order correlation of entropy |
| Precision@100, @200, @500 | Whether the top-K most uncertain predictions overlap with the truly most uncertain images |

---

## Experiments

### Ablations

| ID | What gets tested |
|---|---|
| A | Backbone init — random vs CIFAR-10 pretrained vs ImageNet pretrained |
| B | Loss function — kl vs jsd vs composite, everything else identical |
| C | Training data strategy — soft labels only vs pretrain-then-finetune |
| D | Head architecture — linear vs mlp vs temperature *(bonus)* |

### Robustness checks

| ID | What gets tested |
|---|---|
| A | Annotator subsampling — model stability when using fewer annotators (5, 10, 20, 30, 50) to compute the target distribution |
| B | OOD corruptions — Gaussian noise, Gaussian blur, contrast reduction at 5 severity levels; tracks how predicted entropy responds |
| C | Class-conditional performance — whether the model works equally well across all 10 classes *(bonus)* |

### Explainability

**Grad-CAM** — heatmaps generated for the last residual block (layer4) for both low-entropy (clear) and high-entropy (ambiguous) images. For clear images the heatmap tends to focus on the main object. For ambiguous ones it often spreads across multiple regions.

**Failure case analysis** — test images ranked by `|H_pred − H_true|`; the worst 6 are recorded with their true distribution, predicted distribution, and a note on why the model likely got it wrong.

**Manual disagreement analysis** — the script prints the top 20 high-entropy images with their class vote breakdowns. Each team member should go through these and assign a reason category (ambiguous identity, poor image quality, multiple objects, boundary case between classes, or other). This needs to be done manually as part of the project submission.

---

## What gets saved

Figures go to `results/figures/`, checkpoints to `checkpoints/`.

**Data stage:** `entropy_histogram_full.png`, `per_class_entropy.png`, `annotator_confusion_matrix.png`, `example_grid_low_high_entropy.png`

**Training:** `training_curves_<loss>.png` for each loss function

**Evaluation:** `entropy_scatter_<loss>.png`, `qualitative_examples_<loss>.png`, `metrics_comparison.png`

**Ablations:** `ablation_A_backbone_init.png`, `ablation_B_loss_comparison.png`, `ablation_C_training_data.png`, `ablation_D_head.png`

**Robustness:** `robustness_A_subsampling.png`, `corruption_response.png`, `per_class_kl.png`

**Explainability:** `gradcam_low_entropy.png`, `gradcam_high_entropy.png`, `failure_cases.png`

---

## Notes

- Both datasets download automatically on first run — just needs an internet connection.
- Phase 1 skips itself if the checkpoint already exists. To retrain from scratch, delete `checkpoints/pretrained_resnet18.pt`.
- The manual disagreement analysis (Section 6.4 Analysis 3) is not automated — the script prints the data, but the categorisation needs to be filled in manually.
- Avoid augmentations that change class meaning (vertical flip, colour changes that alter object appearance). Random crop and horizontal flip are safe.

---

## Team info

Max team size: 5
Course: Deep Neural Networks, 3rd Year
Random seed: 42 (same for data splits, model init, everything)
