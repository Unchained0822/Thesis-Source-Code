import argparse
import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix
)

REQUIRED_FILES = [
    ("fusion", "s_fused_test.npy"),
    ("", "y_seq_test.npy"),
    ("rl_threshold", "tau_history.npy"),
]


def must_exist(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing required file: {path}")


def load_npy(path: str) -> np.ndarray:
    must_exist(path)
    return np.load(path, allow_pickle=False)


def rates_from_cm(y_true: np.ndarray, y_pred: np.ndarray):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    return tp, fp, fn, tn, fpr, fnr


def eval_at_threshold(y_true: np.ndarray, scores: np.ndarray, tau: float):
    y_pred = (scores >= tau).astype(int)

    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)

    roc = roc_auc_score(y_true, scores) if len(np.unique(y_true)) > 1 else float("nan")
    pr  = average_precision_score(y_true, scores) if len(np.unique(y_true)) > 1 else float("nan")

    tp, fp, fn, tn, fpr, fnr = rates_from_cm(y_true, y_pred)
    acc = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0

    return {
        "tau": float(tau),
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": float(roc),
        "pr_auc": float(pr),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "flagged": int((y_pred == 1).sum()),
        "true_fraud": int((y_true == 1).sum()),
        "n": int(len(y_true)),
    }


def stability_f1_over_time(y_true: np.ndarray, scores: np.ndarray, tau_series: np.ndarray, batch_size: int):
    f1s = []
    n = len(scores)
    num_batches = int(np.ceil(n / batch_size))

    for i in range(num_batches):
        start = i * batch_size
        end = min(start + batch_size, n)
        tau = float(tau_series[min(i, len(tau_series) - 1)])
        y_pred = (scores[start:end] >= tau).astype(int)
        f1s.append(f1_score(y_true[start:end], y_pred, zero_division=0))

    return float(np.mean(f1s)), float(np.std(f1s))


def get_tau_final(base_dir: str, tau_history: np.ndarray) -> float:
    """
    Preferred: load tau_final.npy if it exists.
    Fallback: use last value of tau_history.
    """
    tau_final_path = os.path.join(base_dir, "rl_threshold", "tau_final.npy")
    if os.path.exists(tau_final_path):
        arr = np.load(tau_final_path, allow_pickle=False)
        return float(arr[0]) if arr.ndim > 0 else float(arr)

    # fallback
    if tau_history.size == 0:
        raise ValueError(f"tau_history is empty; cannot infer tau_final for {base_dir}")
    return float(tau_history[-1])


def summarize_dataset(name: str, base_dir: str, tau0: float, batch_size: int):
    for sub, fn in REQUIRED_FILES:
        p = os.path.join(base_dir, sub, fn) if sub else os.path.join(base_dir, fn)
        must_exist(p)

    scores = load_npy(os.path.join(base_dir, "fusion", "s_fused_test.npy")).astype(np.float32)
    y_true = load_npy(os.path.join(base_dir, "y_seq_test.npy")).astype(np.int32)

    if len(scores) != len(y_true):
        raise ValueError(
            f"[{name}] Length mismatch: s_fused_test={len(scores)} vs y_seq_test={len(y_true)}"
        )

    tau_hist = load_npy(os.path.join(base_dir, "rl_threshold", "tau_history.npy")).astype(np.float32)
    tau_final = get_tau_final(base_dir, tau_hist)

    static_res = eval_at_threshold(y_true, scores, tau0)
    adapt_res  = eval_at_threshold(y_true, scores, tau_final)

    static_mean_f1, static_std_f1 = stability_f1_over_time(
        y_true, scores, np.array([tau0], dtype=np.float32), batch_size
    )
    adapt_mean_f1, adapt_std_f1 = stability_f1_over_time(
        y_true, scores, tau_hist, batch_size
    )

    return {
        "dataset": name,

        # Static
        "static_tau": static_res["tau"],
        "static_acc": static_res["accuracy"],
        "static_prec": static_res["precision"],
        "static_rec": static_res["recall"],
        "static_f1": static_res["f1"],
        "static_roc_auc": static_res["roc_auc"],
        "static_pr_auc": static_res["pr_auc"],
        "static_fpr": static_res["fpr"],
        "static_fnr": static_res["fnr"],
        "static_tp": static_res["tp"],
        "static_fp": static_res["fp"],
        "static_fn": static_res["fn"],
        "static_tn": static_res["tn"],
        "static_flagged": static_res["flagged"],
        "static_stab_mean_f1": static_mean_f1,
        "static_stab_std_f1": static_std_f1,

        # Adaptive
        "adapt_tau": adapt_res["tau"],
        "adapt_acc": adapt_res["accuracy"],
        "adapt_prec": adapt_res["precision"],
        "adapt_rec": adapt_res["recall"],
        "adapt_f1": adapt_res["f1"],
        "adapt_roc_auc": adapt_res["roc_auc"],
        "adapt_pr_auc": adapt_res["pr_auc"],
        "adapt_fpr": adapt_res["fpr"],
        "adapt_fnr": adapt_res["fnr"],
        "adapt_tp": adapt_res["tp"],
        "adapt_fp": adapt_res["fp"],
        "adapt_fn": adapt_res["fn"],
        "adapt_tn": adapt_res["tn"],
        "adapt_flagged": adapt_res["flagged"],
        "adapt_stab_mean_f1": adapt_mean_f1,
        "adapt_stab_std_f1": adapt_std_f1,

        # Counts
        "n_test": static_res["n"],
        "true_fraud": static_res["true_fraud"],
    }


def main():
    ap = argparse.ArgumentParser(description="Tabular summary of Proposed framework metrics across datasets.")
    ap.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        help="Dataset specs as name=base_dir (space-separated). Example: creditcard=./data/processed/creditcard",
    )
    ap.add_argument("--tau0", type=float, default=0.5)
    ap.add_argument("--batch_size", type=int, default=20000)
    ap.add_argument("--out_csv", type=str, default="./outputs/proposed_metrics_summary.csv")
    args = ap.parse_args()

    rows = []
    for spec in args.datasets:
        if "=" not in spec:
            raise ValueError(f"Invalid spec '{spec}'. Use name=base_dir")
        name, base_dir = spec.split("=", 1)
        name = name.strip()
        base_dir = base_dir.strip()

        print(f"\n=== Processing dataset: {name} ===")
        print(f"Base dir: {base_dir}")

        rows.append(summarize_dataset(name, base_dir, args.tau0, args.batch_size))

    df = pd.DataFrame(rows)

    show_cols = [
        "dataset",
        "static_tau", "static_prec", "static_rec", "static_f1", "static_roc_auc", "static_pr_auc", "static_fpr", "static_fnr",
        "adapt_tau",  "adapt_prec",  "adapt_rec",  "adapt_f1",  "adapt_roc_auc",  "adapt_pr_auc",  "adapt_fpr",  "adapt_fnr",
    ]
    print("\n=== PROPOSED FRAMEWORK METRICS (STATIC vs ADAPTIVE) ===")
    print(df[show_cols].to_string(index=False))

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"\n✅ Saved summary CSV to: {args.out_csv}")


if __name__ == "__main__":
    main()