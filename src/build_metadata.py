import os
import csv

# allow local imports when running as script
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import DATASET_ROOT, METADATA_CSV

SPLITS = ["train", "test"]


def parse_filename(filename):
    """
    NORMAL-<PATIENTID>-<SCANORDER>
    BACTERIA-<PATIENTID>-<SCANORDER>
    VIRUS-<PATIENTID>-<SCANORDER>
    """
    name = os.path.splitext(filename)[0]
    parts = name.split("-")

    if len(parts) < 3:
        return None, None, None

    label_text = parts[0]
    patient_id = parts[1]
    try:
        scan_order = int(parts[-1])
    except ValueError:
        scan_order = -1

    return label_text, patient_id, scan_order


def map_label(label_text):
    """
    Binary:
      0 = NORMAL
      1 = PNEUMONIA (any non-NORMAL)
    """
    if label_text == "NORMAL":
        return 0, 0
    else:
        return 1, 1


def main():
    rows = []

    for split in SPLITS:
        split_dir = os.path.join(DATASET_ROOT, split)

        if not os.path.exists(split_dir):
            print(f"[WARNING] Missing split folder: {split_dir}")
            continue

        for root, _, files in os.walk(split_dir):
            for fname in files:
                if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue

                full_path = os.path.join(root, fname)
                label_text, patient_id, scan_order = parse_filename(fname)

                if label_text is None:
                    continue

                binary_class, label_int = map_label(label_text)

                rows.append({
                    "split": split,
                    "file_path": full_path,
                    "file_name": fname,
                    "label_text": label_text,     # NORMAL / BACTERIA / VIRUS
                    "label_int": label_int,       # 0 / 1
                    "binary_class": binary_class, # 0 = normal, 1 = pneumonia
                    "patient_id": patient_id,
                    "scan_order": scan_order
                })

    rows.sort(key=lambda r: (r["split"], r["patient_id"], r["scan_order"]))

    fieldnames = [
        "split",
        "file_path",
        "file_name",
        "label_text",
        "label_int",
        "binary_class",
        "patient_id",
        "scan_order"
    ]

    os.makedirs(os.path.dirname(METADATA_CSV), exist_ok=True)

    with open(METADATA_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\n[build_metadata] Metadata created successfully!")
    print(f"Saved to: {METADATA_CSV}")
    print(f"Total images indexed: {len(rows)}")


if __name__ == "__main__":
    main()
