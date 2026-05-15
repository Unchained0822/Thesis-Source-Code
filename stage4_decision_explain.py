import argparse
import os
import json
import numpy as np
import pandas as pd


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def load_tau_final(rl_dir: str, tau0: float) -> float:
    """
    Loads tau_final from Stage 3 summary JSON (preferred).
    Falls back to tau0 if missing.
    """
    summary_path = os.path.join(rl_dir, "stage3_summary.json")
    if not os.path.exists(summary_path):
        return float(tau0)
    with open(summary_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return float(data.get("tau_final", tau0))


def classify_tag(y: int, yhat: int) -> str:
    if y == 1 and yhat == 1:
        return "TP"
    if y == 0 and yhat == 1:
        return "FP"
    if y == 1 and yhat == 0:
        return "FN"
    return "TN"


def main():
    parser = argparse.ArgumentParser(
        description="Stage 4B: Decision Output & Explainability Report (dataset-agnostic)"
    )
    parser.add_argument("--base_dir", required=True, help="Processed dataset folder (e.g., .\\data\\processed\\paysim)")
    parser.add_argument("--tau0", type=float, default=0.5, help="Static baseline threshold")
    parser.add_argument("--topk", type=int, default=50, help="Number of highest-scoring sequences to include")
    parser.add_argument("--out_csv", default=None, help="Output CSV path (optional)")

    args = parser.parse_args()

    base = args.base_dir
    fusion_dir = os.path.join(base, "fusion")
    rl_dir = os.path.join(base, "rl_threshold")

    # --- Load required arrays ---
    s_test_path = os.path.join(fusion_dir, "s_fused_test.npy")
    y_test_path = os.path.join(base, "y_seq_test.npy")
    xseq_test_path = os.path.join(base, "X_seq_test.npy")

    if not os.path.exists(s_test_path):
        raise FileNotFoundError(f"Missing: {s_test_path} (run Stage 2 first)")
    if not os.path.exists(y_test_path):
        raise FileNotFoundError(f"Missing: {y_test_path} (run Stage 0 first)")
    if not os.path.exists(xseq_test_path):
        raise FileNotFoundError(f"Missing: {xseq_test_path} (Stage 0 should produce it)")

    s_test = np.load(s_test_path).astype(np.float32)
    y_test = np.load(y_test_path).astype(int)

    if len(s_test) != len(y_test):
        raise ValueError(f"Length mismatch: s_fused_test={len(s_test)} vs y_seq_test={len(y_test)}")

    # Infer window size
    X_seq_test = np.load(xseq_test_path)
    window = int(X_seq_test.shape[1])

    # Sequence index and window range (within TEST split)
    seq_idx = np.arange(len(s_test), dtype=np.int64)
    win_start = seq_idx
    win_end = seq_idx + (window - 1)
    win_range = [f"{a}-{b}" for a, b in zip(win_start, win_end)]

    # Thresholds
    tau_static = float(args.tau0)
    tau_adapt = load_tau_final(rl_dir, tau_static)

    # Predictions
    pred_static = (s_test >= tau_static).astype(int)
    pred_adapt = (s_test >= tau_adapt).astype(int)

    # Build full dataframe (all sequences)
    df = pd.DataFrame({
        "sequence_index": seq_idx,
        "window_start_txn_index_test": win_start,
        "window_end_txn_index_test": win_end,
        "window_range_test": win_range,
        "score_fused": s_test,
        "tau_static": tau_static,
        "tau_adaptive": tau_adapt,
        "pred_static": pred_static,
        "pred_adaptive": pred_adapt,
        "true_label": y_test,
    })

    # Add confusion tags for interpretability
    df["tag_static"] = [classify_tag(int(y), int(p)) for y, p in zip(df["true_label"], df["pred_static"])]
    df["tag_adaptive"] = [classify_tag(int(y), int(p)) for y, p in zip(df["true_label"], df["pred_adaptive"])]

    # Pick top-k highest scores for "examples"
    df_top = df.sort_values("score_fused", ascending=False).head(args.topk).reset_index(drop=True)

    # Output path
    if args.out_csv:
        out_csv = args.out_csv
    else:
        out_dir = os.path.join(base, "decision_reports")
        ensure_dir(out_dir)
        out_csv = os.path.join(out_dir, "stage4_topk_report.csv")

    ensure_dir(os.path.dirname(out_csv))
    df_top.to_csv(out_csv, index=False)

    # Print summary counts
    n_static = int(df["pred_static"].sum())
    n_adapt = int(df["pred_adaptive"].sum())
    n_true = int(df["true_label"].sum())

    print("\n=== STAGE 4B: Decision Report ===")
    print(f"Dataset: {base}")
    print(f"Window size: {window}")
    print(f"Static tau={tau_static:.3f} | flagged={n_static}")
    print(f"Adapt  tau={tau_adapt:.3f} | flagged={n_adapt}")
    print(f"True fraud sequences in test: {n_true}")
    print(f"Saved TOP-{args.topk} report to: {out_csv}\n")


if __name__ == "__main__":
    main()
