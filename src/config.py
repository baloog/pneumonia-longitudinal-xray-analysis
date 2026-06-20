import os
import torch

# -----------------------------
# PATHS
# -----------------------------

# Root folder of THIS project
PROJECT_ROOT = r"F:\PythonProject\Pneumonia_longitudinal"

# Raw dataset root (Kaggle chest_xray)
DATASET_ROOT = r"F:\Datasets\pneumonia_longitudinal\chest_xray"

# Subfolders inside project
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
MODELS_DIR = os.path.join(OUTPUTS_DIR, "models")
LOGS_DIR = os.path.join(OUTPUTS_DIR, "logs")
VIS_DIR = os.path.join(OUTPUTS_DIR, "vis")
GRADCAM_DIR = os.path.join(VIS_DIR, "gradcam")
BBOX_DIR = os.path.join(VIS_DIR, "bboxes")

# Metadata / CSVs
METADATA_CSV = os.path.join(DATA_DIR, "metadata.csv")
IMAGE_PREDICTIONS_CSV = os.path.join(DATA_DIR, "image_predictions.csv")
PATIENT_SUMMARY_CSV = os.path.join(DATA_DIR, "patient_longitudinal_summary.csv")
BBOX_RESULTS_CSV = os.path.join(DATA_DIR, "bbox_results.csv")

# Model file
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pt")

# Make sure dirs exist
for d in [DATA_DIR, OUTPUTS_DIR, MODELS_DIR, LOGS_DIR, VIS_DIR, GRADCAM_DIR, BBOX_DIR]:
    os.makedirs(d, exist_ok=True)

# -----------------------------
# TRAINING SETTINGS
# -----------------------------

RANDOM_SEED = 42

# Binary classification: NORMAL (0) vs PNEUMONIA (1)
NUM_CLASSES = 2

IMAGE_SIZE = 224        # for ResNet
BATCH_SIZE = 32
NUM_WORKERS = 4

NUM_EPOCHS = 15
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
VAL_FRACTION = 0.1  # from train split

# -----------------------------
# DEVICE
# -----------------------------

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[config] Using device: {DEVICE}")
