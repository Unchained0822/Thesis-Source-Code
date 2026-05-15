import argparse
import os
import json
import numpy as np


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def save_array(path, arr):
    ensure_dir(os.path.dirname(path))
    np.save(path, arr)


def minmax_fit(x):
    return float(np.min(x)), float(np.max(x))


def minmax_transform(x, xmin, xmax, eps=1e-8):
    return (x - xmin) / (xmax - xmin + eps)


def stats(arr):
    return {
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
    }


def point_to_sequence_scores(s_point, window):
    """
    Align point-level IF scores to sequence-level
    Each sequence uses the score of its LAST transaction.
    """
    return s_point[window - 1:]


def main():
    parser = argparse.ArgumentParser(description="Stage 2: Hybrid Score Fusion (dataset-agnostic)")
    parser.add_argument("--base_dir", required=True, help="Processed dataset folder")
    parser.add_argument("--alpha", type=float, default=0.5, help="Weight for IF score")
    args = parser.parse_args()

    base = args.base_dir
    if_dir = os.path.join(base, "iforest")
    ae_dir = os.path.join(base, "lstm_ae")
    out_dir = os.path.join(base, "fusion")

    ensure_dir(out_dir)

    print("\n=== STAGE 2: Hybrid Fusion ===")
    print("Base:", base)

    # Load point scores
    s_if_train = np.load(os.path.join(if_dir, "s_if_train.npy"))
    s_if_val = np.load(os.path.join(if_dir, "s_if_val.npy"))
    s_if_test = np.load(os.path.join(if_dir, "s_if_test.npy"))

    # Load sequence errors
    e_train = np.load(os.path.join(ae_dir, "e_ae_train.npy"))
    e_val = np.load(os.path.join(ae_dir, "e_ae_val.npy"))
    e_test = np.load(os.path.join(ae_dir, "e_ae_test.npy"))

    # Infer window size
    X_point_train = np.load(os.path.join(base, "X_point_train.npy"))
    X_seq_train = np.load(os.path.join(base, "X_seq_train.npy"))
    window = X_seq_train.shape[1]

    print(f"Inferred window size: {window}")

    # Align IF to sequence-level
    s_if_train_seq = point_to_sequence_scores(s_if_train, window)
    s_if_val_seq = point_to_sequence_scores(s_if_val, window)
    s_if_test_seq = point_to_sequence_scores(s_if_test, window)

    # Normalize using TRAIN stats only
    if_min, if_max = minmax_fit(s_if_train_seq)
    ae_min, ae_max = minmax_fit(e_train)

    s_if_train_norm = minmax_transform(s_if_train_seq, if_min, if_max)
    s_if_val_norm = minmax_transform(s_if_val_seq, if_min, if_max)
    s_if_test_norm = minmax_transform(s_if_test_seq, if_min, if_max)

    s_ae_train_norm = minmax_transform(e_train, ae_min, ae_max)
    s_ae_val_norm = minmax_transform(e_val, ae_min, ae_max)
    s_ae_test_norm = minmax_transform(e_test, ae_min, ae_max)

    # Hybrid fusion
    alpha = args.alpha
    s_train_fused = alpha * s_if_train_norm + (1 - alpha) * s_ae_train_norm
    s_val_fused = alpha * s_if_val_norm + (1 - alpha) * s_ae_val_norm
    s_test_fused = alpha * s_if_test_norm + (1 - alpha) * s_ae_test_norm

    # Save fused scores
    save_array(os.path.join(out_dir, "s_fused_train.npy"), s_train_fused)
    save_array(os.path.join(out_dir, "s_fused_val.npy"), s_val_fused)
    save_array(os.path.join(out_dir, "s_fused_test.npy"), s_test_fused)

    meta = {
        "stage": "2",
        "alpha": alpha,
        "window": window,
        "if_train_stats": stats(s_if_train_seq),
        "ae_train_stats": stats(e_train),
        "fusion_train_stats": stats(s_train_fused),
    }

    with open(os.path.join(out_dir, "stage2_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\n✅ Stage 2 complete (Hybrid Fusion).")
    print("Fused Train:", stats(s_train_fused))
    print("Fused Val  :", stats(s_val_fused))
    print("Fused Test :", stats(s_test_fused))
    print("Saved to:", out_dir)


if __name__ == "__main__":
    main()
