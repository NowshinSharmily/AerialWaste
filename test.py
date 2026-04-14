"""
Test Script — AerialWaste Parallel Ensemble
=============================================
Evaluates a trained checkpoint on the test split of a given fold and prints
per-class and weighted-average metrics (Accuracy, Precision, Sensitivity,
F1-Score, Specificity) matching the paper's reporting format.

Usage:
    python test.py --data-root /path/to/dataset --fold 1
    python test.py --data-root /path/to/dataset --fold 1 --weights weights/fold_1_best.pt
    python test.py --data-root /path/to/dataset --fold 1 --save-probs
"""

import argparse
import os

import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix
)

from dataset import AerialWasteDataset
from model import ParallelEnsembleModel


SPLITS_DIR  = "splits"
WEIGHTS_DIR = "weights"
BATCH_SIZE  = 64
NUM_WORKERS = 4
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES     = ["negative", "positive"]


@torch.no_grad()
def predict(model, loader):
    model.eval()
    all_probs, all_preds, all_labels = [], [], []
    for imgs, labels in loader:
        imgs   = imgs.to(DEVICE)
        logits = model(imgs)
        probs  = torch.softmax(logits, dim=1).cpu()
        all_probs.extend(probs.tolist())
        all_preds.extend(probs.argmax(1).tolist())
        all_labels.extend(labels.tolist())
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def compute_metrics(y_true, y_pred):
    """Returns per-class and weighted-average metrics matching paper format."""
    cm = confusion_matrix(y_true, y_pred)
    rec_neg = cm[0, 0] / (cm[0, 0] + cm[0, 1])  # sensitivity of negative
    rec_pos = cm[1, 1] / (cm[1, 0] + cm[1, 1])  # sensitivity of positive
    # Specificity of class C = recall of the other class
    spec_neg, spec_pos = rec_pos, rec_neg

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0)
    wp, wr, wf1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0)
    w_neg = sup[0] / len(y_true)
    w_pos = sup[1] / len(y_true)
    wspec = spec_neg * w_neg + spec_pos * w_pos
    acc   = accuracy_score(y_true, y_pred) * 100

    rows = []
    for i, cls in enumerate(CLASSES):
        spec = spec_neg if i == 0 else spec_pos
        rows.append({
            "Class":       cls,
            "Accuracy":    round(acc, 2),
            "Precision":   round(prec[i] * 100, 2),
            "Sensitivity": round(rec[i] * 100, 2),
            "F1-Score":    round(f1[i] * 100, 2),
            "Specificity": round(spec * 100, 2),
        })
    rows.append({
        "Class":       "Weighted Average",
        "Accuracy":    round(acc, 2),
        "Precision":   round(wp * 100, 2),
        "Sensitivity": round(wr * 100, 2),
        "F1-Score":    round(wf1 * 100, 2),
        "Specificity": round(wspec * 100, 2),
    })
    return rows


def print_results(rows, fold):
    print(f"\n{'─'*62}")
    print(f"  Test Results — Fold {fold}")
    print(f"{'─'*62}")
    header = f"  {'Class':<20} {'Acc':>6} {'Prec':>6} {'Sens':>6} {'F1':>6} {'Spec':>6}"
    print(header)
    print(f"  {'─'*58}")
    for r in rows:
        print(f"  {r['Class']:<20} {r['Accuracy']:>6.2f} {r['Precision']:>6.2f} "
              f"{r['Sensitivity']:>6.2f} {r['F1-Score']:>6.2f} {r['Specificity']:>6.2f}")
    print(f"{'─'*62}\n")


def main(args):
    csv_path = os.path.join(SPLITS_DIR, f"fold_{args.fold}.csv")
    test_ds  = AerialWasteDataset(csv_path, args.data_root, "test")
    loader   = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=True)

    # Load checkpoint
    weights_path = args.weights or os.path.join(WEIGHTS_DIR, f"fold_{args.fold}_best.pt")
    ckpt  = torch.load(weights_path, map_location=DEVICE)
    model = ParallelEnsembleModel(num_classes=2, pretrained=False).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded: {weights_path}")
    if "val_f1" in ckpt:
        print(f"Checkpoint val F1: {ckpt['val_f1']:.2f}%  (epoch {ckpt.get('epoch','?')})")

    y_true, y_pred, y_probs = predict(model, loader)
    rows = compute_metrics(y_true, y_pred)
    print_results(rows, args.fold)

    # Optionally save per-image probabilities
    if args.save_probs:
        split_df  = pd.read_csv(csv_path)
        test_imgs = split_df[split_df["split"] == "test"]["image_path"].tolist()
        out_df = pd.DataFrame({
            "image_path": test_imgs,
            "label":      y_true,
            "pred":       y_pred,
            "prob_negative": y_probs[:, 0],
            "prob_positive": y_probs[:, 1],
        })
        out_path = os.path.join(WEIGHTS_DIR, f"fold_{args.fold}_test_probs.csv")
        out_df.to_csv(out_path, index=False)
        print(f"Per-image probabilities saved to: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test ParallelEnsembleModel on AerialWaste")
    parser.add_argument("--data-root",   required=True, help="Root directory of the dataset")
    parser.add_argument("--fold",        type=int, default=1, choices=range(1, 6),
                        help="Fold number (1–5)")
    parser.add_argument("--weights",     default=None,
                        help="Path to checkpoint (.pt). Defaults to weights/fold_N_best.pt")
    parser.add_argument("--save-probs",  action="store_true",
                        help="Save per-image softmax probabilities to CSV")
    main(parser.parse_args())
