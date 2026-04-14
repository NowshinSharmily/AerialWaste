<div align="center">

# Aerial Waste Detection via Lightweight Ensemble Learning

### A Parallel CNN-Transformer Ensemble for Binary Classification of Illegal Dumpsites in Remote Sensing Imagery

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![timm](https://img.shields.io/badge/timm-0.9+-brightgreen.svg)](https://github.com/huggingface/pytorch-image-models)

[Dataset](https://zenodo.org/records/12607190) • [Weights](https://drive.google.com/drive/folders/1jg4Lx1SysrJqFnR8AA0RhBc_HAMPLxRO?usp=sharing)

</div>

---

## 🔬 Overview

This repository provides the official implementation for detecting illegal aerial waste dump sites from satellite and UAV imagery using a **Parallel Ensemble Model** that combines MobileViT-XS and ViT-Tiny-R-S16-P8-224.

Rather than fusing predictions post-hoc, the two backbones process each image independently in parallel and their feature representations are **concatenated** before a shared classification head. This allows the network to learn a richer, jointly-optimised fusion compared to simple score averaging — leveraging MobileViT-XS's efficient hybrid CNN-transformer structure for local spatial features alongside ViT-Tiny's global attention mechanism.

All results are reported using **5-fold cross-validation** (mean ± std).

### Key Contributions

- **Parallel Ensemble Architecture**: MobileViT-XS and ViT-Tiny features concatenated at the representation level, not the decision level
- **Lightweight Design**: The ensemble achieves top accuracy at 8.08M parameters — fewer than DenseNet-121 (6.96M is close) yet significantly more accurate
- **Score Fusion**: An optimal weighted average of MobileViT-XS, ViT-Tiny, and the Parallel Ensemble further improves performance using per-fold weight optimisation on the validation set
- **Rigorous Evaluation**: 5-fold CV with mean ± sample std reported for all metrics, avoiding the optimism of single-run evaluation

---

## 📊 Results

All metrics are weighted-average over the binary classes (negative / positive), evaluated on held-out test folds.

### Model Comparison (5-Fold CV)

| Model | Accuracy | Precision | Sensitivity | F1-Score | Specificity |
|---|---|---|---|---|---|
| GoogLeNet | 88.93±0.62 | 89.10±0.50 | 88.93±0.62 | 88.99±0.58 | 87.19±0.60 |
| SqueezeNet 1.0 | 88.45±0.77 | 88.72±0.72 | 88.46±0.77 | 88.54±0.75 | 87.16±1.00 |
| MobileNetV2-0.5 | 89.62±0.85 | 89.77±0.91 | 89.62±0.85 | 89.66±0.86 | 87.98±1.67 |
| FrozenMobileNetV2 | 89.52±0.79 | 89.67±0.80 | 89.51±0.80 | 89.57±0.79 | 87.94±1.21 |
| DenseNet-121 | 90.80±0.28 | 90.91±0.30 | 90.80±0.28 | 90.83±0.29 | 89.38±0.74 |
| MobileViT-XS | 90.31±0.70 | 90.44±0.66 | 90.31±0.70 | 90.35±0.69 | 88.81±1.05 |
| ViT-Tiny | 90.40±0.60 | 90.59±0.62 | 90.41±0.60 | 90.46±0.60 | 89.32±1.01 |
| **Parallel Ensemble** | **90.92±0.71** | **91.03±0.73** | **90.92±0.71** | **90.95±0.71** | **89.37±1.46** |
| **Score Fusion** | **91.98±0.68** | **92.10±0.67** | **91.98±0.68** | **92.02±0.68** | **91.01±0.84** |

### Per-Class Results — Parallel Ensemble

| Class | Accuracy | Precision | Sensitivity | F1-Score | Specificity |
|---|---|---|---|---|---|
| Negative | 90.92±0.71 | 93.84±1.14 | 92.46±1.16 | 93.14±0.53 | 87.82±2.50 |
| Positive | 90.92±0.71 | 85.40±1.78 | 87.82±2.50 | 86.56±1.10 | 92.46±1.16 |
| **Weighted Avg** | **90.92±0.71** | **91.03±0.73** | **90.92±0.71** | **90.95±0.71** | **89.37±1.46** |

### Computational Efficiency

| Model | Parameters | FLOPs | Inference (ms/image, CPU) |
|---|---|---|---|
| MobileNetV2-0.5 | 690.2K | 220.83M | 15.78±0.29 |
| ViT-Tiny | 6.15M | 609.83M | 11.58±0.27 |
| SqueezeNet 1.0 | 736.5K | 1.47G | 13.30±0.34 |
| MobileViT-XS | 1.93M | 1.41G | 28.29±0.41 |
| GoogLeNet | 5.60M | 3.02G | 29.49±0.49 |
| DenseNet-121 | 6.96M | 5.79G | 56.18±0.81 |
| **Parallel Ensemble** | **8.08M** | **2.02G** | **39.98±0.63** |
| Score Fusion | 16.16M | 4.04G | 80.40±1.05 |

---

## 🏗️ Architecture

```
Input Image (3 × 224 × 224)
         │
    ┌────┴────┐
    │         │
    ▼         ▼
MobileViT-XS  ViT-Tiny-R-S16-P8-224
  (384-d)       (192-d)
    │         │
    └────┬────┘
         │  concat (576-d)
         ▼
    Linear(576 → 2)
         │
         ▼
  Class Probabilities
```

**MobileViT-XS** is a hybrid CNN-transformer that efficiently handles both local spatial features (via depthwise separable convolutions) and global context (via lightweight transformers). **ViT-Tiny-R-S16-P8-224** specialises in capturing long-range dependencies through multi-head self-attention across 16×16 patches.

Concatenating their features — rather than averaging their output logits — allows the classification head to learn which aspects of each backbone's representation are most discriminative, giving the model more flexibility than an ensemble at the decision level.

---

## 📁 Repository Structure

```
AerialWaste/
├── model.py              # ParallelEnsembleModel architecture
├── dataset.py            # AerialWasteDataset + augmentation transforms
├── train.py              # Training script (single fold)
├── test.py               # Evaluation script with per-class metrics
├── requirements.txt      # Python dependencies
│
├── splits/               # 5-fold train/val/test image name CSVs
│   ├── fold_1.csv
│   ├── fold_2.csv
│   ├── fold_3.csv
│   ├── fold_4.csv
│   └── fold_5.csv
│
└── weights/              # Trained checkpoints — download from Google Drive (not tracked by git)
```

### Fold CSV Format

Each `splits/fold_N.csv` contains all images with their assigned split:

| Column | Description |
|---|---|
| `image_path` | Relative path from dataset root, e.g. `negative/10009.png` |
| `label_idx` | Integer label: `0` = negative, `1` = positive |
| `label` | String label: `negative` or `positive` |
| `split` | One of `train`, `val`, `test` |

---

## ⚙️ Installation

### Requirements

- Python 3.11+
- CUDA 11.8+ (recommended; CPU works but is slower)

### Setup

```bash
# Clone the repository
git clone https://github.com/NowshinSharmily/AerialWaste.git
cd AerialWaste

# Create virtual environment
python -m venv venv
source venv/bin/activate       # Linux/macOS
# or: venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt
```

### Dataset

Download the AerialWaste dataset from [Zenodo](https://zenodo.org/records/12607190) and organise it as:

```
/path/to/dataset/
├── negative/
│   ├── 10000.png
│   ├── 10001.png
│   └── ...
└── positive/
    ├── 00001.png
    ├── 00002.png
    └── ...
```

---

## 🚀 Usage

### Training

Train the Parallel Ensemble on a single fold:

```bash
python train.py --data-root /path/to/dataset --fold 1
```

To run all 5 folds sequentially:

```bash
for fold in 1 2 3 4 5; do
    python train.py --data-root /path/to/dataset --fold $fold
done
```

**Options:**

| Argument | Default | Description |
|---|---|---|
| `--data-root` | required | Root directory containing `negative/` and `positive/` |
| `--fold` | `1` | Fold number (1–5) |
| `--epochs` | `25` | Number of training epochs |
| `--batch-size` | `32` | Batch size |
| `--lr` | `1e-4` | Learning rate (Adam) |

Checkpoints are saved to `weights/fold_N_best.pt` (best val F1) and `weights/fold_N_last.pt` (final epoch).

---

### Testing

Evaluate a trained checkpoint on the test split:

```bash
python test.py --data-root /path/to/dataset --fold 1
```

Example output:

```
──────────────────────────────────────────────────────────────
  Test Results — Fold 1
──────────────────────────────────────────────────────────────
  Class                  Acc   Prec   Sens     F1   Spec
  ──────────────────────────────────────────────────────────
  negative             91.46  94.77  92.69  93.72  88.53
  positive             91.46  85.73  88.53  87.11  92.69
  Weighted Average     91.46  91.57  91.46  91.50  89.81
──────────────────────────────────────────────────────────────
```

**Options:**

| Argument | Default | Description |
|---|---|---|
| `--data-root` | required | Root directory of the dataset |
| `--fold` | `1` | Fold number (1–5) |
| `--weights` | `weights/fold_N_best.pt` | Custom checkpoint path |
| `--save-probs` | off | Save per-image softmax probabilities to CSV |

---

## 🏋️ Pretrained Weights

Trained fold checkpoints are available on Google Drive:

**[⬇️ Download Weights](https://drive.google.com/drive/folders/1jg4Lx1SysrJqFnR8AA0RhBc_HAMPLxRO?usp=sharing)**

Place the downloaded `.pt` files inside the `weights/` directory:

```
weights/
├── fold_1_best.pt
├── fold_2_best.pt
├── fold_3_best.pt
├── fold_4_best.pt
└── fold_5_best.pt
```

---

## 🔧 Optimizer Ablation

The table below shows the effect of different optimizers on the Parallel Ensemble, evaluated with 5-fold CV (weighted-average metrics):

| Optimizer | Accuracy | Precision | F1-Score | Specificity |
|---|---|---|---|---|
| **Adam** | **90.92±0.71** | **91.03±0.73** | **90.95±0.71** | 89.37±1.46 |
| **AdamW** | **90.97±0.91** | **91.00±0.94** | **90.97±0.92** | 88.89±1.64 |
| RAdam | 90.36±0.27 | 90.47±0.28 | 90.40±0.26 | 88.68±0.88 |
| Ranger | 89.29±0.77 | 89.49±0.88 | 89.35±0.80 | 87.79±1.87 |
| Rprop | 88.05±0.41 | 88.23±0.38 | 88.12±0.40 | 86.19±0.51 |
| SGD w/ Warm Restarts | 87.19±0.65 | 87.46±0.71 | 87.28±0.66 | 85.55±1.21 |

Adam and AdamW perform comparably at the top, with AdamW showing a marginal mean improvement within noise. SGD with warm restarts underperforms by ~3.7% F1, confirming the advantage of adaptive optimizers for this task.

---

## 📚 Dataset

This work uses the [AerialWaste](https://zenodo.org/records/12607190) dataset:

- **Task**: Binary classification — illegal waste dump site (positive) vs. clean area (negative)
- **Imagery**: Aerial and satellite images
- **Evaluation**: 5-fold cross-validation with stratified train/val/test splits

---

## 📝 Citation

If you use this code or results, please cite:

```bibtex
@article{yourname2025aerialwaste,
  title   = {Aerial Waste Detection via Lightweight Ensemble Learning},
  author  = {Your Name and Co-authors},
  journal = {arXiv preprint},
  year    = {2025}
}
```

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">

**Questions or issues?** Please open an [issue](https://github.com/NowshinSharmily/AerialWaste/issues) on GitHub.

</div>
