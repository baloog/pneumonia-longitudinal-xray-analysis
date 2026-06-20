import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import torch
import torch.nn as nn
from torchvision import models
from scipy import ndimage

from config import (
    IMAGE_PREDICTIONS_CSV,
    PATIENT_SUMMARY_CSV,
    BBOX_RESULTS_CSV,
    BBOX_DIR,
    DEVICE,
    NUM_CLASSES,
    IMAGE_SIZE,
)
from dataset import PneumoniaDataset
from transforms import get_transforms
from gradcam_utils import GradCAM

MAX_PATIENTS_PER_CLASS = 5          # improved + worsened
HEATMAP_THRESHOLD = 0.5             # slightly lower than before
MIN_COMPONENT_AREA = 50             # ignore tiny blobs


def load_model():
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, NUM_CLASSES)

    from config import BEST_MODEL_PATH
    state_dict = torch.load(BEST_MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


def select_patients():
    if not os.path.exists(PATIENT_SUMMARY_CSV):
        raise FileNotFoundError(PATIENT_SUMMARY_CSV)

    summary = pd.read_csv(PATIENT_SUMMARY_CSV)

    improved = summary[summary["trajectory_label"] == "improved"]["patient_id"].tolist()
    worsened = summary[summary["trajectory_label"] == "worsened"]["patient_id"].tolist()

    improved_ids = improved[:MAX_PATIENTS_PER_CLASS]
    worsened_ids = worsened[:MAX_PATIENTS_PER_CLASS]

    print(f"[bboxes] Selected {len(improved_ids)} improved and {len(worsened_ids)} worsened patients.")
    return improved_ids, worsened_ids


def get_patient_scans(pred_df, patient_id):
    g = pred_df[pred_df["patient_id"] == patient_id].copy()
    g.sort_values("scan_order", inplace=True)
    return g


def extract_bboxes_from_heatmap(heatmap, threshold=HEATMAP_THRESHOLD, min_area=MIN_COMPONENT_AREA):
    """
    heatmap: (H, W) in [0,1] – already resized to IMAGE_SIZE.
    Returns list of (x_min, y_min, x_max, y_max).
    """
    mask = heatmap >= threshold
    labeled, num_components = ndimage.label(mask)

    bboxes = []
    for comp_id in range(1, num_components + 1):
        ys, xs = np.where(labeled == comp_id)
        if len(xs) == 0:
            continue
        area = len(xs)
        if area < min_area:
            continue

        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()
        bboxes.append((int(x_min), int(y_min), int(x_max), int(y_max)))

    return bboxes


def run_gradcam_on_image(model, cam, img_path, p_pneu, out_name):
    """
    Runs Grad-CAM for class 1 (pneumonia) on a single image,
    extracts multiple bounding boxes, and saves overlay.
    """
    # Original image
    orig_img = Image.open(img_path).convert("RGB")

    # For visualization, resize to IMAGE_SIZE
    vis_img = orig_img.resize((IMAGE_SIZE, IMAGE_SIZE))

    # Transform for model (same as eval transform)
    tf = get_transforms(train=False)
    input_tensor = tf(orig_img).unsqueeze(0).to(DEVICE)

    # Compute raw Grad-CAM heatmap (small, e.g. 7x7 or 14x14)
    raw_heatmap = cam.generate(input_tensor, class_idx=1)  # (h, w) in [0,1]

    # --- KEY FIX: UPSCALE HEATMAP TO IMAGE_SIZE ---
    h, w = raw_heatmap.shape
    zoom_y = IMAGE_SIZE / h
    zoom_x = IMAGE_SIZE / w
    heatmap_resized = ndimage.zoom(raw_heatmap, (zoom_y, zoom_x), order=1)
    heatmap_resized = np.clip(heatmap_resized, 0.0, 1.0)

    # Now find connected components / bounding boxes on resized heatmap
    bboxes = extract_bboxes_from_heatmap(heatmap_resized)

    # Draw GREEN rectangles (thick) on vis_img
    draw = ImageDraw.Draw(vis_img)
    for (x_min, y_min, x_max, y_max) in bboxes:
        draw.rectangle([x_min, y_min, x_max, y_max], outline="lime", width=3)

    out_path = os.path.join(BBOX_DIR, out_name)
    vis_img.save(out_path)

    return bboxes, out_path


def main():
    if not os.path.exists(IMAGE_PREDICTIONS_CSV):
        raise FileNotFoundError(IMAGE_PREDICTIONS_CSV)
    if not os.path.exists(PATIENT_SUMMARY_CSV):
        raise FileNotFoundError(PATIENT_SUMMARY_CSV)

    pred_df = pd.read_csv(IMAGE_PREDICTIONS_CSV)

    improved_ids, worsened_ids = select_patients()
    patient_ids = improved_ids + worsened_ids

    if len(patient_ids) == 0:
        print("[bboxes] No improved or worsened patients found.")
        return

    model = load_model()
    target_layer = model.layer4[-1]  # ResNet last block
    cam = GradCAM(model, target_layer)

    bbox_rows = []

    for pid in patient_ids:
        scans = get_patient_scans(pred_df, pid)
        if len(scans) == 0:
            continue

        # Prefer pneumonia scans; else fallback
        pneu_scans = scans[scans["true_label"] == 1]
        if len(pneu_scans) >= 2:
            use_scans = [pneu_scans.iloc[0], pneu_scans.iloc[-1]]
        elif len(pneu_scans) == 1:
            use_scans = [pneu_scans.iloc[0]]
        else:
            use_scans = [scans.iloc[0], scans.iloc[-1]] if len(scans) > 1 else [scans.iloc[0]]

        for row in use_scans:
            img_path = row["file_path"]
            file_name = row["file_name"]
            scan_order = int(row["scan_order"])
            p_pneu = float(row["p_pneu"])

            out_name = f"PID-{pid}_scan-{scan_order}_{file_name}"
            bboxes, out_path = run_gradcam_on_image(
                model, cam, img_path, p_pneu, out_name
            )

            if not bboxes:
                bbox_rows.append({
                    "patient_id": pid,
                    "file_name": file_name,
                    "scan_order": scan_order,
                    "p_pneu": p_pneu,
                    "bbox_index": -1,
                    "x_min": None,
                    "y_min": None,
                    "x_max": None,
                    "y_max": None,
                    "image_path": out_path,
                })
            else:
                for idx, (x_min, y_min, x_max, y_max) in enumerate(bboxes):
                    bbox_rows.append({
                        "patient_id": pid,
                        "file_name": file_name,
                        "scan_order": scan_order,
                        "p_pneu": p_pneu,
                        "bbox_index": idx,
                        "x_min": x_min,
                        "y_min": y_min,
                        "x_max": x_max,
                        "y_max": y_max,
                        "image_path": out_path,
                    })

    if bbox_rows:
        bbox_df = pd.DataFrame(bbox_rows)
        bbox_df.to_csv(BBOX_RESULTS_CSV, index=False)
        print(f"[bboxes] Saved bbox results to: {BBOX_RESULTS_CSV}")
        print(f"[bboxes] Total bbox rows: {len(bbox_df)}")
    else:
        print("[bboxes] No bounding boxes were generated.")


if __name__ == "__main__":
    main()
