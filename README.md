<div align="center">

# Automated Landfill Detection Using Deep Learning

### A Comparative Study of Lightweight and Custom Architectures with the AerialWaste Dataset

[![arXiv](https://img.shields.io/badge/arXiv-2508.18315-b31b1b.svg)](https://arxiv.org/abs/2508.18315)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![timm](https://img.shields.io/badge/timm-0.9+-brightgreen.svg)](https://github.com/huggingface/pytorch-image-models)

[Paper](https://arxiv.org/abs/2508.18315) • [Dataset](https://zenodo.org/records/12607190) • [Weights](https://drive.google.com/drive/folders/1jg4Lx1SysrJqFnR8AA0RhBc_HAMPLxRO?usp=sharing)

</div>

---

## 🔬 Overview

This repository provides the official implementation for detecting illegal aerial waste dump sites from satellite and UAV imagery using a **Parallel Ensemble Model** that combines MobileViT-XS and ViT-Tiny-R-S16-P8-224.

This work adopts a **hybrid fusion strategy** operating at two complementary levels:

1. **Late Feature Fusion (Parallel Ensemble)** — MobileViT-XS and ViT-Tiny process each image independently and their feature representations are concatenated before a shared classification head. This lets the network learn a jointly-optimised fusion of MobileViT-XS's efficient hybrid CNN-transformer structure for local spatial features and ViT-Tiny's global attention mechanism, rather than simply averaging decisions.

2. **Score Fusion** — The softmax outputs of MobileViT-XS, ViT-Tiny, and the Parallel Ensemble are combined via an optimally-weighted average, treating all three models as an ensemble at the decision level. This second fusion stage complements the first by incorporating the diversity of all three independently-trained predictors.

Together, the two stages form a hybrid fusion pipeline: feature-level fusion inside the Parallel Ensemble, followed by score-level fusion across the three models.

All results are reported using **5-fold cross-validation** (mean ± std).

### Key Contributions

- **Hybrid Fusion**: Feature-level concatenation inside the Parallel Ensemble followed by score-level fusion across all three models
- **Lightweight Design**: 8.08M parameters for the Parallel Ensemble, achieving strong performance without the overhead of large backbone networks
- **Optimal Score Fusion Weights**: Per-fold weights optimised on the validation set, ensuring no leakage from test data into weight selection
- **Rigorous Evaluation**: 5-fold CV with mean ± sample std reported for all metrics, avoiding the optimism of single-run evaluation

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

**Stage 1 — Late Feature Fusion**: The two backbones run in parallel and their 384-d and 192-d feature vectors are concatenated into a 576-d representation. A single linear layer then learns to fuse these complementary features into a final classification decision.

**Stage 2 — Score Fusion**: The softmax outputs of MobileViT-XS, ViT-Tiny, and the Parallel Ensemble are combined with weights optimised per fold on the validation set, forming a three-model ensemble at the decision level. This hybrid approach captures diversity at both the feature and decision levels.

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

## 📚 Dataset

This work uses the [AerialWaste](https://zenodo.org/records/12607190) dataset:

- **Task**: Binary classification — illegal waste dump site (positive) vs. clean area (negative)
- **Imagery**: Aerial and satellite images
- **Evaluation**: 5-fold cross-validation with stratified train/val/test splits

---

## 📝 Citation

If you use this code or results, please cite:

```bibtex
@article{sharmily2025automated,
  title={Automated Landfill Detection Using Deep Learning: A Comparative Study of Lightweight and Custom Architectures with the AerialWaste Dataset},
  author={Sharmily, Nowshin and Sarmun, Rusab and Chowdhury, Muhammad EH and Hussain, Mir Hamidul and Kashem, Saad Bin Abul and Majid, Molla E and Khandakar, Amith},
  journal={arXiv preprint arXiv:2508.18315},
  year={2025}
}
```

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">

**Questions or issues?** Please open an [issue](https://github.com/NowshinSharmily/AerialWaste/issues) on GitHub.

</div>
