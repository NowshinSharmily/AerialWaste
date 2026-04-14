"""
Training Script — AerialWaste Parallel Ensemble
================================================
Trains the ParallelEnsembleModel for one fold and saves the best checkpoint.

Usage:
    python train.py --data-root /path/to/dataset --fold 1
    python train.py --data-root /path/to/dataset --fold 1 --epochs 30 --lr 1e-4

Output:
    weights/fold_<N>_best.pt   — best checkpoint (highest val F1)
    weights/fold_<N>_last.pt   — final epoch checkpoint
"""

import argparse
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score

from dataset import AerialWasteDataset
from model import ParallelEnsembleModel


# ── Defaults ────────────────────────────────────────────────────────────────
SPLITS_DIR   = "splits"
WEIGHTS_DIR  = "weights"
BATCH_SIZE   = 32
EPOCHS       = 25
LR           = 1e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS  = 4
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, all_preds, all_labels = 0.0, [], []
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        logits = model(imgs)
        loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        all_preds.extend(logits.argmax(1).cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
    n    = len(all_labels)
    acc  = accuracy_score(all_labels, all_preds) * 100
    wf1  = f1_score(all_labels, all_preds, average="weighted") * 100
    return total_loss / n, acc, wf1


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        logits       = model(imgs)
        total_loss  += criterion(logits, labels).item() * len(labels)
        all_preds.extend(logits.argmax(1).cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
    n   = len(all_labels)
    acc = accuracy_score(all_labels, all_preds) * 100
    wf1 = f1_score(all_labels, all_preds, average="weighted") * 100
    return total_loss / n, acc, wf1


def main(args):
    os.makedirs(WEIGHTS_DIR, exist_ok=True)

    csv_path = os.path.join(SPLITS_DIR, f"fold_{args.fold}.csv")
    train_ds = AerialWasteDataset(csv_path, args.data_root, "train")
    val_ds   = AerialWasteDataset(csv_path, args.data_root, "val")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=True)

    model     = ParallelEnsembleModel(num_classes=2, pretrained=True).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_f1 = 0.0
    print(f"\nFold {args.fold}  |  Device: {DEVICE}  |  Train: {len(train_ds)}  Val: {len(val_ds)}\n")
    print(f"{'Epoch':>5}  {'Train Loss':>10}  {'Train Acc':>9}  "
          f"{'Val Loss':>8}  {'Val Acc':>7}  {'Val F1':>6}  {'Time':>6}")
    print("-" * 65)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc, _    = train_one_epoch(model, train_loader, criterion, optimizer)
        vl_loss, vl_acc, vl_f1 = evaluate(model, val_loader, criterion)
        scheduler.step()
        elapsed = time.time() - t0

        print(f"{epoch:>5}  {tr_loss:>10.4f}  {tr_acc:>8.2f}%  "
              f"{vl_loss:>8.4f}  {vl_acc:>6.2f}%  {vl_f1:>5.2f}%  {elapsed:>5.1f}s")

        if vl_f1 > best_val_f1:
            best_val_f1 = vl_f1
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "val_f1": vl_f1, "val_acc": vl_acc},
                       os.path.join(WEIGHTS_DIR, f"fold_{args.fold}_best.pt"))
            print(f"         ↑ best checkpoint saved (val F1={vl_f1:.2f}%)")

    torch.save({"epoch": args.epochs, "model_state_dict": model.state_dict()},
               os.path.join(WEIGHTS_DIR, f"fold_{args.fold}_last.pt"))
    print(f"\nTraining complete. Best val F1: {best_val_f1:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ParallelEnsembleModel on AerialWaste")
    parser.add_argument("--data-root",   required=True, help="Root directory of the dataset")
    parser.add_argument("--fold",        type=int, default=1, choices=range(1, 6),
                        help="Fold number (1–5)")
    parser.add_argument("--epochs",      type=int,   default=EPOCHS)
    parser.add_argument("--batch-size",  type=int,   default=BATCH_SIZE)
    parser.add_argument("--lr",          type=float, default=LR)
    main(parser.parse_args())
