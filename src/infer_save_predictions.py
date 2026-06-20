import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

from config import (
    METADATA_CSV, IMAGE_PREDICTIONS_CSV,
    BEST_MODEL_PATH, BATCH_SIZE, NUM_WORKERS,
    DEVICE, NUM_CLASSES
)
from dataset import PneumoniaDataset
from transforms import get_transforms


def load_model():
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, NUM_CLASSES)

    state_dict = torch.load(BEST_MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


def main():
    df = pd.read_csv(METADATA_CSV)

    tf = get_transforms(train=False)
    dataset = PneumoniaDataset(df, transform=tf)
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=NUM_WORKERS,
        pin_memory=True
    )

    model = load_model()
    all_rows = []

    softmax = nn.Softmax(dim=1)

    with torch.no_grad():
        for batch in loader:
            images, labels, patient_ids, scan_orders, file_names, splits = batch
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            probs = softmax(outputs)
            p_normal = probs[:, 0].cpu().numpy()
            p_pneu = probs[:, 1].cpu().numpy()
            preds = probs.argmax(dim=1).cpu().numpy()

            for i in range(images.size(0)):
                all_rows.append({
                    "split": splits[i],
                    "file_name": file_names[i],
                    "file_path": df.loc[df["file_name"] == file_names[i]]["file_path"].iloc[0],
                    "patient_id": patient_ids[i],
                    "scan_order": int(scan_orders[i]),
                    "true_label": int(labels[i].cpu().item()),
                    "pred_label": int(preds[i]),
                    "p_normal": float(p_normal[i]),
                    "p_pneu": float(p_pneu[i])
                })

    out_df = pd.DataFrame(all_rows)
    out_df.sort_values(["split", "patient_id", "scan_order"], inplace=True)
    out_df.to_csv(IMAGE_PREDICTIONS_CSV, index=False)

    print(f"[infer] Saved predictions to: {IMAGE_PREDICTIONS_CSV}")
    print(f"[infer] Total rows: {len(out_df)}")


if __name__ == "__main__":
    main()
