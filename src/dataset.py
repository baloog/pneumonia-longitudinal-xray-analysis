import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from torch.utils.data import Dataset
from PIL import Image


class PneumoniaDataset(Dataset):
    """
    Wraps rows from metadata.csv in a PyTorch Dataset.
    Returns:
      image (tensor), label (int), patient_id (str),
      scan_order (int), file_name (str), split (str)
    """
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["file_path"]
        img = Image.open(img_path).convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        label = int(row["binary_class"])
        patient_id = str(row["patient_id"])
        scan_order = int(row["scan_order"])
        file_name = row["file_name"]
        split = row["split"]

        return img, label, patient_id, scan_order, file_name, split
