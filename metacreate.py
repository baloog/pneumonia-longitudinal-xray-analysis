import os
import csv

# ================== CONFIGURE ==================
BASE_DIR = r"F:\Datasets\pneumonia_longitudinal\chest_xray"
OUTPUT_CSV = r"F:\PythonProject\Pneumonia_longitudinal\metadata.csv"
# ==============================================

SPLITS = ["train", "test"]  # change if you also have 'val'


def parse_filename(fname):
    """
    Expected patterns (no extension):
      NORMAL-<PATIENTID>-<SCANORDER>
      BACTERIA-<PATIENTID>-<SCANORDER>
      VIRUS-<PATIENTID>-<SCANORDER>
    Returns:
      label_text, patient_id, scan_order_int
    """
    name = os.path.splitext(fname)[0]
    parts = name.split("-")
    if len(parts) < 3:
        return None, None, None

    label_text = parts[0]           # NORMAL / BACTERIA / VIRUS
    patient_id = parts[1]           # middle number (full patient id)
    scan_order_str = parts[-1]      # last part -> "0001", "0002", ...

    try:
        scan_order = int(scan_order_str)
    except ValueError:
        scan_order = -1

    return label_text, patient_id, scan_order


def map_label_to_int(label_text):
    """
    Map text labels to integers for ML:
      0 -> NORMAL
      1 -> BACTERIA
      2 -> VIRUS
    """
    if label_text == "NORMAL":
        return 0
    elif label_text == "BACTERIA":
        return 1
    elif label_text == "VIRUS":
        return 2
    else:
        return -1


def main():
    rows = []

    for split in SPLITS:
        split_dir = os.path.join(BASE_DIR, split)

        # train has subfolders NORMAL and PNEUMONIA;
        # inside PNEUMONIA we still have filenames starting with BACTERIA/VIRUS
        for root, dirs, files in os.walk(split_dir):
            for fname in files:
                if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue

                full_path = os.path.join(root, fname)

                label_text, patient_id, scan_order = parse_filename(fname)
                if label_text is None:
                    continue

                label_int = map_label_to_int(label_text)

                # derive high-level class (0 = normal, 1 = any pneumonia)
                if label_text == "NORMAL":
                    binary_class = 0
                else:
                    binary_class = 1  # any pneumonia

                rows.append({
                    "split": split,              # train / test
                    "file_path": full_path,
                    "file_name": fname,
                    "label_text": label_text,    # NORMAL / BACTERIA / VIRUS
                    "label_int": label_int,      # 0 / 1 / 2
                    "binary_class": binary_class,# 0=normal, 1=pneumonia
                    "patient_id": patient_id,
                    "scan_order": scan_order,
                })

    # write CSV
    fieldnames = [
        "split",
        "file_path",
        "file_name",
        "label_text",
        "label_int",
        "binary_class",
        "patient_id",
        "scan_order",
    ]

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Metadata saved to: {OUTPUT_CSV}")
    print(f"Total rows: {len(rows)}")


if __name__ == "__main__":
    main()
import os
import csv

# ================== CONFIGURE ==================
BASE_DIR = r"F:\Datasets\pneumonia_longitudinal\chest_xray"
OUTPUT_CSV = r"F:\PythonProject\Pneumonia_longitudinal\metadata.csv"
# ==============================================

SPLITS = ["train", "test"]  # change if you also have 'val'


def parse_filename(fname):
    """
    Expected patterns (no extension):
      NORMAL-<PATIENTID>-<SCANORDER>
      BACTERIA-<PATIENTID>-<SCANORDER>
      VIRUS-<PATIENTID>-<SCANORDER>
    Returns:
      label_text, patient_id, scan_order_int
    """
    name = os.path.splitext(fname)[0]
    parts = name.split("-")
    if len(parts) < 3:
        return None, None, None

    label_text = parts[0]           # NORMAL / BACTERIA / VIRUS
    patient_id = parts[1]           # middle number (full patient id)
    scan_order_str = parts[-1]      # last part -> "0001", "0002", ...

    try:
        scan_order = int(scan_order_str)
    except ValueError:
        scan_order = -1

    return label_text, patient_id, scan_order


def map_label_to_int(label_text):
    """
    Map text labels to integers for ML:
      0 -> NORMAL
      1 -> BACTERIA
      2 -> VIRUS
    """
    if label_text == "NORMAL":
        return 0
    elif label_text == "BACTERIA":
        return 1
    elif label_text == "VIRUS":
        return 2
    else:
        return -1


def main():
    rows = []

    for split in SPLITS:
        split_dir = os.path.join(BASE_DIR, split)

        # train has subfolders NORMAL and PNEUMONIA;
        # inside PNEUMONIA we still have filenames starting with BACTERIA/VIRUS
        for root, dirs, files in os.walk(split_dir):
            for fname in files:
                if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue

                full_path = os.path.join(root, fname)

                label_text, patient_id, scan_order = parse_filename(fname)
                if label_text is None:
                    continue

                label_int = map_label_to_int(label_text)

                # derive high-level class (0 = normal, 1 = any pneumonia)
                if label_text == "NORMAL":
                    binary_class = 0
                else:
                    binary_class = 1  # any pneumonia

                rows.append({
                    "split": split,              # train / test
                    "file_path": full_path,
                    "file_name": fname,
                    "label_text": label_text,    # NORMAL / BACTERIA / VIRUS
                    "label_int": label_int,      # 0 / 1 / 2
                    "binary_class": binary_class,# 0=normal, 1=pneumonia
                    "patient_id": patient_id,
                    "scan_order": scan_order,
                })

    # write CSV
    fieldnames = [
        "split",
        "file_path",
        "file_name",
        "label_text",
        "label_int",
        "binary_class",
        "patient_id",
        "scan_order",
    ]

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Metadata saved to: {OUTPUT_CSV}")
    print(f"Total rows: {len(rows)}")


if __name__ == "__main__":
    main()
