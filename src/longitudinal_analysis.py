import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from config import IMAGE_PREDICTIONS_CSV, PATIENT_SUMMARY_CSV

DELTA_THRESHOLD = 0.15  # 15% change to call improved/worsened


def classify_trajectory(num_scans, p_first, p_last, delta, threshold=DELTA_THRESHOLD):
    if num_scans == 1:
        label = "single_scan"
        explanation = (
            f"Only one scan available (p_pneu = {p_first:.2f}); "
            "trend cannot be determined."
        )
        return label, explanation

    if delta <= -threshold:
        label = "improved"
        explanation = (
            f"p_pneu decreased from {p_first:.2f} to {p_last:.2f} "
            f"over {num_scans} scans (Δ = {delta:.2f}) → classified as improved."
        )
    elif delta >= threshold:
        label = "worsened"
        explanation = (
            f"p_pneu increased from {p_first:.2f} to {p_last:.2f} "
            f"over {num_scans} scans (Δ = {delta:.2f}) → classified as worsened."
        )
    else:
        label = "stable_or_uncertain"
        explanation = (
            f"p_pneu changed from {p_first:.2f} to {p_last:.2f} "
            f"over {num_scans} scans (Δ = {delta:.2f}), below the "
            f"{threshold:.2f} threshold → classified as stable/uncertain."
        )

    return label, explanation


def main():
    if not os.path.exists(IMAGE_PREDICTIONS_CSV):
        raise FileNotFoundError(f"Cannot find {IMAGE_PREDICTIONS_CSV}")

    df = pd.read_csv(IMAGE_PREDICTIONS_CSV)
    df_sorted = df.sort_values(["patient_id", "scan_order"])

    patient_rows = []

    for patient_id, group in df_sorted.groupby("patient_id"):
        num_scans = len(group)
        first_row = group.iloc[0]
        last_row = group.iloc[-1]

        first_scan_order = int(first_row["scan_order"])
        last_scan_order = int(last_row["scan_order"])

        p_first = float(first_row["p_pneu"])
        p_last = float(last_row["p_pneu"])
        delta = p_last - p_first

        trajectory_label, explanation = classify_trajectory(
            num_scans=num_scans,
            p_first=p_first,
            p_last=p_last,
            delta=delta,
            threshold=DELTA_THRESHOLD,
        )

        patient_rows.append({
            "patient_id": patient_id,
            "num_scans": num_scans,
            "first_scan_order": first_scan_order,
            "last_scan_order": last_scan_order,
            "p_first": p_first,
            "p_last": p_last,
            "delta_p": delta,
            "trajectory_label": trajectory_label,
            "explanation": explanation,
        })

    out_df = pd.DataFrame(patient_rows)
    out_df.sort_values("patient_id", inplace=True)
    out_df.to_csv(PATIENT_SUMMARY_CSV, index=False)

    print(f"[longitudinal] Saved patient summary to: {PATIENT_SUMMARY_CSV}")
    print(f"[longitudinal] Total patients: {len(out_df)}")


if __name__ == "__main__":
    main()
