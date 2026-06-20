import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import time
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
from sklearn.model_selection import train_test_split

from config import (
    METADATA_CSV, BEST_MODEL_PATH, LOGS_DIR,
    BATCH_SIZE, NUM_WORKERS, NUM_EPOCHS,
    LEARNING_RATE, WEIGHT_DECAY, DEVICE,
    NUM_CLASSES, VAL_FRACTION, RANDOM_SEED
)
from dataset import PneumoniaDataset
from transforms import get_transforms


def create_dataloaders():
    df = pd.read_csv(METADATA_CSV)
    df_train = df[df["split"] == "train"].copy()

    train_df, val_df = train_test_split(
        df_train,
        test_size=VAL_FRACTION,
        random_state=RANDOM_SEED,
        stratify=df_train["binary_class"],
    )

    train_tf = get_transforms(train=True)
    val_tf = get_transforms(train=False)

    train_ds = PneumoniaDataset(train_df, transform=train_tf)
    val_ds = PneumoniaDataset(val_df, transform=val_tf)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )

    return train_loader, val_loader


def build_model():
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, NUM_CLASSES)
    return model


def train():
    torch.manual_seed(RANDOM_SEED)

    train_loader, val_loader = create_dataloaders()
    model = build_model().to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    best_val_acc = 0.0
    os.makedirs(LOGS_DIR, exist_ok=True)
    log_path = os.path.join(LOGS_DIR, "training_log.txt")

    with open(log_path, "w") as log_file:
        log_file.write("epoch,train_loss,train_acc,val_loss,val_acc\n")

        for epoch in range(1, NUM_EPOCHS + 1):
            start = time.time()
            # ---- TRAIN ----
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0

            for batch in train_loader:
                images, labels, *_ = batch
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

            train_loss = running_loss / total
            train_acc = correct / total

            # ---- VALIDATION ----
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for batch in val_loader:
                    images, labels, *_ = batch
                    images = images.to(DEVICE)
                    labels = labels.to(DEVICE)

                    outputs = model(images)
                    loss = criterion(outputs, labels)

                    val_loss += loss.item() * images.size(0)
                    _, preds = torch.max(outputs, 1)
                    val_correct += (preds == labels).sum().item()
                    val_total += labels.size(0)

            val_loss = val_loss / val_total
            val_acc = val_correct / val_total

            elapsed = time.time() - start

            print(
                f"Epoch [{epoch}/{NUM_EPOCHS}] "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
                f"Time: {elapsed:.1f}s"
            )

            log_file.write(
                f"{epoch},{train_loss:.4f},{train_acc:.4f},{val_loss:.4f},{val_acc:.4f}\n"
            )
            log_file.flush()

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), BEST_MODEL_PATH)
                print(f"[train] New best model saved: {BEST_MODEL_PATH} (val_acc={val_acc:.4f})")

    print("[train] Training complete.")


if __name__ == "__main__":
    train()
