# Pneumonia Longitudinal Analysis

This repository contains a PyTorch workflow for binary pneumonia detection on chest X-ray images and patient-level longitudinal trajectory analysis. The pipeline indexes a Kaggle-style chest X-ray dataset, trains a ResNet-18 classifier, exports image-level pneumonia probabilities, summarizes within-patient probability changes over scan order, and generates Grad-CAM-based localization overlays for selected improved and worsened cases.

The project is intended for research prototyping and publication support. It is not a clinical diagnostic tool.

## Project Overview

The workflow has five stages:

1. Build metadata from the image folder structure and filename pattern.
2. Train a binary classifier for `NORMAL` versus `PNEUMONIA`.
3. Run inference for every indexed image and save image-level probabilities.
4. Aggregate image-level predictions into patient-level longitudinal summaries.
5. Generate Grad-CAM heatmap-derived bounding boxes for representative trajectory cases.

Current generated artifacts in this workspace include:

| Artifact | Description |
| --- | --- |
| `data/metadata.csv` | Indexed image metadata for 5,856 images. |
| `outputs/models/best_model.pt` | Best validation checkpoint from ResNet-18 training. |
| `data/image_predictions.csv` | Image-level model predictions and pneumonia probabilities. |
| `data/patient_longitudinal_summary.csv` | Patient-level trajectory labels for 3,081 patient IDs. |
| `data/bbox_results.csv` | Grad-CAM-derived bounding box coordinates and overlay image paths. |
| `outputs/vis/bboxes/` | Saved bounding-box visualizations. |

## Repository Structure

```text
.
+-- data/
|   +-- metadata.csv
|   +-- image_predictions.csv
|   +-- patient_longitudinal_summary.csv
|   +-- bbox_results.csv
+-- outputs/
|   +-- logs/training_log.txt
|   +-- models/best_model.pt
|   +-- vis/bboxes/
+-- src/
|   +-- build_metadata.py
|   +-- config.py
|   +-- dataset.py
|   +-- generate_boxes.py
|   +-- gradcam_utils.py
|   +-- infer_save_predictions.py
|   +-- longitudinal_analysis.py
|   +-- train_classifier.py
|   +-- transforms.py
+-- requirements.txt
```

## Data Assumptions

The metadata builder expects a Kaggle chest X-ray-style directory layout:

```text
chest_xray/
+-- train/
|   +-- NORMAL/
|   +-- PNEUMONIA/
+-- test/
    +-- NORMAL/
    +-- PNEUMONIA/
```

Image filenames are expected to follow this project-specific pattern:

```text
NORMAL-<PATIENT_ID>-<SCAN_ORDER>.jpeg
BACTERIA-<PATIENT_ID>-<SCAN_ORDER>.jpeg
VIRUS-<PATIENT_ID>-<SCAN_ORDER>.jpeg
```

Labels are mapped to binary classes:

| Source label | Binary class | Meaning |
| --- | ---: | --- |
| `NORMAL` | 0 | Normal |
| `BACTERIA` | 1 | Pneumonia |
| `VIRUS` | 1 | Pneumonia |

Paths are configured in `src/config.py`. Before running the pipeline on another machine, update:

```python
PROJECT_ROOT = r"F:\PythonProject\Pneumonia_longitudinal"
DATASET_ROOT = r"F:\Datasets\pneumonia_longitudinal\chest_xray"
```

## Environment Setup

Create and activate a Python environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Core dependencies include PyTorch, torchvision, pandas, NumPy, Pillow, matplotlib, SciPy, and scikit-learn.

## Reproducing the Pipeline

Run commands from the repository root.

### 1. Build Metadata

```powershell
python src\build_metadata.py
```

Output:

```text
data/metadata.csv
```

This file contains split, path, filename, label, patient ID, and scan order fields.

### 2. Train the Classifier

```powershell
python src\train_classifier.py
```

Training uses an ImageNet-pretrained ResNet-18 with a two-class classification head. The train split is divided into training and validation subsets using a 10% validation fraction with stratification by binary class.

Outputs:

```text
outputs/models/best_model.pt
outputs/logs/training_log.txt
```

The current training log reports a best validation accuracy of `0.9866` at epoch 15.

### 3. Save Image-Level Predictions

```powershell
python src\infer_save_predictions.py
```

Output:

```text
data/image_predictions.csv
```

Key columns:

| Column | Description |
| --- | --- |
| `true_label` | Ground-truth binary label. |
| `pred_label` | Predicted binary label. |
| `p_normal` | Predicted probability for the normal class. |
| `p_pneu` | Predicted probability for the pneumonia class. |

### 4. Run Longitudinal Analysis

```powershell
python src\longitudinal_analysis.py
```

Output:

```text
data/patient_longitudinal_summary.csv
```

The analysis compares each patient's first and last available scan by pneumonia probability:

```text
delta_p = p_last - p_first
```

Trajectory labels are assigned using a threshold of `0.15`:

| Label | Rule |
| --- | --- |
| `improved` | `delta_p <= -0.15` |
| `worsened` | `delta_p >= 0.15` |
| `stable_or_uncertain` | Absolute change below threshold |
| `single_scan` | Only one scan available |

Current trajectory counts:

| Trajectory label | Count |
| --- | ---: |
| `single_scan` | 1,751 |
| `stable_or_uncertain` | 1,314 |
| `improved` | 11 |
| `worsened` | 5 |

### 5. Generate Grad-CAM Bounding Box Visualizations

```powershell
python src\generate_boxes.py
```

Outputs:

```text
data/bbox_results.csv
outputs/vis/bboxes/
```

The script selects up to five improved and five worsened patients, computes Grad-CAM heatmaps for the pneumonia class, thresholds connected components, and draws bounding boxes on resized X-ray images.

## Model and Analysis Details

| Component | Setting |
| --- | --- |
| Backbone | ResNet-18 |
| Pretraining | ImageNet weights |
| Image size | 224 x 224 |
| Batch size | 32 |
| Epochs | 15 |
| Optimizer | Adam |
| Learning rate | 1e-4 |
| Weight decay | 1e-4 |
| Validation fraction | 0.10 of training split |
| Random seed | 42 |
| Grad-CAM target layer | `model.layer4[-1]` |
| Grad-CAM target class | Pneumonia class, index 1 |

Training augmentations:

- Resize to 224 x 224
- Random horizontal flip
- Random rotation up to 10 degrees
- ImageNet normalization

Evaluation preprocessing:

- Resize to 224 x 224
- ImageNet normalization

## Current Dataset Summary

The current `data/metadata.csv` contains:

| Split | Images |
| --- | ---: |
| `train` | 5,232 |
| `test` | 624 |

Class distribution:

| Label | Images |
| --- | ---: |
| `NORMAL` | 1,583 |
| `BACTERIA` | 2,780 |
| `VIRUS` | 1,493 |

## Publication Notes

This repository supports a longitudinal framing by treating filename-derived patient IDs and scan orders as repeated observations. The patient-level analysis uses model-estimated pneumonia probability as a quantitative imaging score and classifies change between the first and last scan using a fixed probability threshold.

For a manuscript or report, clearly state:

- Patient identity and scan order are inferred from filenames, not from clinical metadata.
- The model performs binary normal-versus-pneumonia classification; bacterial and viral pneumonia are combined.
- Longitudinal trajectory labels are based on predicted probability changes, not radiologist-confirmed temporal progression.
- Grad-CAM boxes are weak localization visualizations derived from classifier attention, not supervised lesion annotations.
- Validation accuracy is measured on a split from the training subset unless an external validation cohort is added.

## Limitations

- The pipeline depends on absolute local paths in `src/config.py`.
- The patient-level design assumes the filename pattern contains valid patient IDs and scan ordering.
- The available data may include many single-scan patients, limiting longitudinal inference.
- Grad-CAM localization is qualitative and threshold-sensitive.
- No external clinical validation, calibration analysis, or subgroup performance analysis is included by default.

## License and Data

This repository does not include the original chest X-ray dataset. Follow the license and usage terms of the dataset source. Model outputs and derived CSV files should be handled according to the data governance requirements of the source dataset and publication venue.
