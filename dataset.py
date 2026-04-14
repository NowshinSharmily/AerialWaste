"""
AerialWaste Dataset
====================
Loads images from a fold CSV produced by splits/fold_N.csv.
Expected CSV columns: image_path, label_idx, label, split
"""

import os
from PIL import Image
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms


TRAIN_TRANSFORMS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

EVAL_TRANSFORMS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


class AerialWasteDataset(Dataset):
    def __init__(self, csv_path: str, data_root: str, split: str):
        """
        Args:
            csv_path:  Path to a splits/fold_N.csv file.
            data_root: Root directory containing 'negative/' and 'positive/' folders.
            split:     One of 'train', 'val', 'test'.
        """
        df = pd.read_csv(csv_path)
        self.df        = df[df["split"] == split].reset_index(drop=True)
        self.data_root = data_root
        self.transform = TRAIN_TRANSFORMS if split == "train" else EVAL_TRANSFORMS

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        path  = os.path.join(self.data_root, row["image_path"])
        image = Image.open(path).convert("RGB")
        label = int(row["label_idx"])
        return self.transform(image), label
