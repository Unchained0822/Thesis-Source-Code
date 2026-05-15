import os
import numpy as np
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

# Update paths if your folders differ
DATASETS = {
    "Kaggle": r".\data\processed\creditcard",
    "PaySim": r".\data\processed\paysim",
    "IEEE": r".\data\processed\ieee",
}

# How many tau values (from the end of tau_history) to use for stability
# Increase if you have longer training; 30 is usually enough.
STABILITY_LAST_K = 30


def load_tau_adaptive(rl_dir: str) -> float:
    """
    Adaptive-only rule:
    - Prefer tau_final.npy if present
    - Else use the last value of tau_history.npy
    - If neither exists, raise an error (no static fallback)
    """
    tau_final_path = os.path.join(rl_dir, "tau_final.npy")
    tau_hist_path = os.path.join(rl_dir, "tau_history.npy")

    if os.path.exists(tau_final_path):
        tau_final = float(np.load(tau_final_path)[0])
        return tau_final

    if os.path.exists(tau_hist_path):
        tau_hist = np.load(tau_hist_path)
        if tau_hist.size == 0:
            raise RuntimeError(f"tau_history.npy exists but is empty in: {rl_dir}")
        return float(tau_hist[-1])

    raise FileNotFoundError(
        f"Adaptive evaluation requires tau_final.npy or tau_history.npy.\n"
        f"Not found in: {rl_dir}\n"
        f"Please re-run Stage 3 for this dataset."
    )


def load_tau_history(rl_dir: str) -> np.ndarray:
    """
    Loads tau_history.npy if available; otherwise returns empty array.
    Used for detection stability computation (F1 StdDev).
    """
    tau_hist_path = os.path.join(rl_dir, "tau_history.npy")
    if os.path.exists(tau_hist_path):
        tau_hist = np.load(tau_hist_path)
        return tau_hist.astype(float).ravel()
    return np.array([], dtype=float)


def compute_f1_stddev(y_true: np.ndarray, scores: np.ndarray, tau_hist: np.ndarray, last_k: int = 30) -> float:
    """
    Detection Stability (F1 StdDev):
    Computes F1 for multiple tau values (from tau_history) and returns std dev.
    If tau_history is missing/too short, returns NaN.
    """
    if tau_hist.size < 2:
        return float("nan")

    # Use last K tau values (or all if shorter)
    k = min(last_k, tau_hist.size)
    taus = tau_hist[-k:]

    f1s = []
    for t in taus:
        y_pred = (scores >= t).astype(int)
        f1s.append(f1_score(y_true, y_pred, zero_division=0))

    return float(np.std(f1s, ddof=0))  # population std (consistent with many reports)


def compute_metrics(y_true: np.ndarray, scores: np.ndarray, tau: float, f1_stddev: float) -> dict:
    """
    Computes thresholded classification metrics + ranking metrics + stability metric.
    """
    y_pred = (scores >= tau).astype(int)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    # Ranking metrics (threshold-independent)
    roc = roc_auc_score(y_true, scores) if len(np.unique(y_true)) > 1 else float("nan")
    pr = average_precision_score(y_true, scores) if len(np.unique(y_true)) > 1 else float("nan")

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return {
        "Tau": tau,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1": f1,
        "ROC-AUC": roc,
        "PR-AUC": pr,
        "FPR": fpr,
        "FNR": fnr,
        "F1_StdDev": f1_stddev,  # Detection Stability
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "Fraud_Count": int(np.sum(y_true)),
        "Flagged_Count": int(np.sum(y_pred)),
        "N": int(len(y_true)),
    }


def print_table(title: str, rows: dict):
    """
    rows: dict[name -> metrics dict]
    """
    print("\n" + "=" * 150)
    print(title)
    print("=" * 150)
    print(
        f"{'Dataset':<10} {'Tau':>7} {'Acc':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} "
        f"{'ROC-AUC':>10} {'PR-AUC':>10} {'FPR':>8} {'FNR':>8} {'F1Std':>8} "
        f"{'TP':>7} {'FP':>7} {'FN':>7} {'TN':>9} {'Fraud':>8} {'Flagged':>9} {'N':>9}"
    )
    print("-" * 150)

    for name, m in rows.items():
        f1std = m["F1_StdDev"]
        f1std_str = f"{f1std:>8.4f}" if np.isfinite(f1std) else f"{'nan':>8}"

        print(
            f"{name:<10} "
            f"{m['Tau']:>7.3f} "
            f"{m['Accuracy']:>8.4f} "
            f"{m['Precision']:>8.4f} "
            f"{m['Recall']:>8.4f} "
            f"{m['F1']:>8.4f} "
            f"{m['ROC-AUC']:>10.4f} "
            f"{m['PR-AUC']:>10.4f} "
            f"{m['FPR']:>8.4f} "
            f"{m['FNR']:>8.4f} "
            f"{f1std_str} "
            f"{m['TP']:>7d} "
            f"{m['FP']:>7d} "
            f"{m['FN']:>7d} "
            f"{m['TN']:>9d} "
            f"{m['Fraud_Count']:>8d} "
            f"{m['Flagged_Count']:>9d} "
            f"{m['N']:>9d}"
        )


def average_metrics(rows: dict) -> dict:
    """
    Simple mean across datasets for continuous metrics.
    Also sums counts (TP/FP/FN/TN/Fraud/Flagged/N) for a global view.
    """
    keys_mean = ["Tau", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "FPR", "FNR", "F1_StdDev"]
    keys_sum = ["TP", "FP", "FN", "TN", "Fraud_Count", "Flagged_Count", "N"]

    avg = {}
    for k in keys_mean:
        vals = [rows[d][k] for d in rows]
        # ignore NaN in mean (e.g., if stability cannot be computed)
        avg[k] = float(np.nanmean(vals))

    for k in keys_sum:
        avg[k] = int(np.sum([rows[d][k] for d in rows]))

    return avg


def main():
    adaptive_results = {}

    for dataset_name, dataset_dir in DATASETS.items():
        fusion_dir = os.path.join(dataset_dir, "fusion")
        rl_dir = os.path.join(dataset_dir, "rl_threshold")

        fused_path = os.path.join(fusion_dir, "s_fused_test.npy")
        y_path = os.path.join(dataset_dir, "y_seq_test.npy")

        if not os.path.exists(fused_path):
            raise FileNotFoundError(f"Missing fused test scores: {fused_path}\nRun Stage 2 first.")
        if not os.path.exists(y_path):
            raise FileNotFoundError(f"Missing test labels: {y_path}\nRun Stage 0 first.")
        if not os.path.isdir(rl_dir):
            raise FileNotFoundError(f"Missing Stage 3 folder: {rl_dir}\nRun Stage 3 first.")

        scores_test = np.load(fused_path)
        y_test = np.load(y_path)

        tau_adapt = load_tau_adaptive(rl_dir)
        tau_hist = load_tau_history(rl_dir)
        f1_stddev = compute_f1_stddev(y_test, scores_test, tau_hist, last_k=STABILITY_LAST_K)

        adaptive_results[dataset_name] = compute_metrics(y_test, scores_test, tau_adapt, f1_stddev)

    # Print Adaptive results per dataset
    print_table("ADAPTIVE (RL) THRESHOLD RESULTS — ALL DATASETS (with Detection Stability)", adaptive_results)

    # Print averages
    avg = average_metrics(adaptive_results)

    print("\n" + "=" * 150)
    print("AVERAGE ADAPTIVE METRICS ACROSS DATASETS (Simple Mean of Metrics + Summed Counts)")
    print("=" * 150)
    print(
        f"{'Type':<10} {'Tau':>7} {'Acc':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} "
        f"{'ROC-AUC':>10} {'PR-AUC':>10} {'FPR':>8} {'FNR':>8} {'F1Std':>8} "
        f"{'TP':>7} {'FP':>7} {'FN':>7} {'TN':>9} {'Fraud':>8} {'Flagged':>9} {'N':>9}"
    )
    print("-" * 150)

    f1std = avg["F1_StdDev"]
    f1std_str = f"{f1std:>8.4f}" if np.isfinite(f1std) else f"{'nan':>8}"

    print(
        f"{'Adaptive':<10} "
        f"{avg['Tau']:>7.3f} "
        f"{avg['Accuracy']:>8.4f} "
        f"{avg['Precision']:>8.4f} "
        f"{avg['Recall']:>8.4f} "
        f"{avg['F1']:>8.4f} "
        f"{avg['ROC-AUC']:>10.4f} "
        f"{avg['PR-AUC']:>10.4f} "
        f"{avg['FPR']:>8.4f} "
        f"{avg['FNR']:>8.4f} "
        f"{f1std_str} "
        f"{avg['TP']:>7d} "
        f"{avg['FP']:>7d} "
        f"{avg['FN']:>7d} "
        f"{avg['TN']:>9d} "
        f"{avg['Fraud_Count']:>8d} "
        f"{avg['Flagged_Count']:>9d} "
        f"{avg['N']:>9d}"
    )


if __name__ == "__main__":
    main()