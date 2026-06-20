import os
from collections import defaultdict

# ====== CONFIGURE THIS PATH ======
BASE_DIR = r"F:\Datasets\pneumonia_longitudinal\chest_xray"
# =================================

TRAIN_DIR = os.path.join(BASE_DIR, "train")
NORMAL_DIR = os.path.join(TRAIN_DIR, "NORMAL")
PNEUMONIA_DIR = os.path.join(TRAIN_DIR, "PNEUMONIA")


def get_patient_info(folder):
    """
    Parse filenames of the form:
        LABEL-PATIENTID-SCANORDER.jpg
    and return:
        - set of patient_ids
        - dict: patient_id -> list of (scan_order_int, label, filename, full_path)
    """
    patient_ids = set()
    patient_scans = defaultdict(list)

    for fname in os.listdir(folder):
        # keep only image files
        if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        name = os.path.splitext(fname)[0]  # drop extension
        parts = name.split("-")

        # Expect at least: LABEL-PATIENTID-SCANORDER
        if len(parts) < 3:
            # skip weird files, if any
            continue

        label = parts[0]          # NORMAL / BACTERIA / VIRUS
        patient_id = parts[1]     # full patient id (all digits in the middle)
        scan_order_str = parts[-1]

        # convert scan order like "0001" -> 1
        try:
            scan_order = int(scan_order_str)
        except ValueError:
            scan_order = 0

        full_path = os.path.join(folder, fname)

        patient_ids.add(patient_id)
        patient_scans[patient_id].append(
            (scan_order, label, fname, full_path)
        )

    return patient_ids, patient_scans


def main():
    print("Reading NORMAL folder...")
    normal_ids, normal_scans = get_patient_info(NORMAL_DIR)
    print(f"Total unique NORMAL patients: {len(normal_ids)}")

    print("\nReading PNEUMONIA folder...")
    pneu_ids, pneu_scans = get_patient_info(PNEUMONIA_DIR)
    print(f"Total unique PNEUMONIA patients: {len(pneu_ids)}")

    # Patients who had pneumonia AND have at least one normal scan
    recovered_patients = normal_ids.intersection(pneu_ids)
    print("\n===== RECOVERED PATIENT CHECK =====")
    print(f"Patients appearing in BOTH PNEUMONIA and NORMAL: {len(recovered_patients)}")

    if not recovered_patients:
        print("No patients found with both pneumonia and normal scans.")
        return

    # Show timelines for a few recovered patients
    print("\nShowing timelines for up to 5 recovered patients:\n")
    for i, pid in enumerate(sorted(recovered_patients)):
        if i >= 5:
            break

        print(f"--- Patient ID: {pid} ---")

        # combine pneumonia + normal scans
        combined = []

        # pneumonia scans (state = 'PNEUMONIA')
        for scan in pneu_scans.get(pid, []):
            scan_order, label, fname, path = scan
            combined.append((scan_order, "PNEUMONIA", label, fname, path))

        # normal scans (state = 'NORMAL')
        for scan in normal_scans.get(pid, []):
            scan_order, label, fname, path = scan
            combined.append((scan_order, "NORMAL", label, fname, path))

        # sort by scan order to get temporal sequence
        combined.sort(key=lambda x: x[0])

        for scan_order, state, label, fname, path in combined:
            print(f"  t={scan_order:04d} | state={state:9s} | label={label:8s} | file={fname}")

        print()

    print("Done.")


if __name__ == "__main__":
    main()
