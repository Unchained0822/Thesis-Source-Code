"""
stage0_paysim_preprocessing.py
Stage 0 (PaySim): Input Preprocessing & Sequence Construction

Outputs saved to: data/processed/paysim/
- X_point_train.npy, X_point_val.npy, X_point_test.npy
- y_train.npy, y_val.npy, y_test.npy
- X_seq_train.npy, X_seq_val.npy, X_seq_test.npy
- y_seq_train.npy, y_seq_val.npy, y_seq_test.npy
- feature_names.txt
- stage0_meta.json

What it does (PaySim-specific):
- Loads Paysim.csv
- Sorts by step (chronological)
- Drops ID columns (nameOrig, nameDest)
- One-hot encodes "type"
- Standardizes numeric features using train-only statistics
- Splits chronologically: 70% train / 15% val / 15% test
- Builds fixed-size sequences with sliding window
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


PAYSim_LABEL_COL = "isFraud"
PAYSim_TIME_COL = "step"
PAYSim_TYPE_COL = "type"
DROP_COLS_DEFAULT = ["nameOrig", "nameDest"]  # ID-like columns (not stable features)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def describe_array(name: str, arr: np.ndarray) -> str:
    arr = np.asarray(arr)
    return (
        f"{name}: shape={arr.shape} "
        f"min={np.min(arr):.6f} max={np.max(arr):.6f} mean={np.mean(arr):.6f}"
    )


def build_sequences(X: np.ndarray, y: np.ndarray, window: int):
    """
    Sliding window sequences.
    Decision label is the label of the LAST transaction in the window:
        y_seq[i] = y[i+window-1]
    """
    n = X.shape[0]
    if n < window:
        raise ValueError(f"Not enough rows ({n}) to build sequences of window={window}")

    X_seq = np.stack([X[i:i+window] for i in range(n - window + 1)], axis=0)
    y_seq = y[window - 1:]
    return X_seq, y_seq


def chrono_split(df: pd.DataFrame, train_ratio=0.70, val_ratio=0.15):
    """
    Chronological split: first train_ratio as train, next val_ratio as val, rest as test.
    """
    n = len(df)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_test = n - n_train - n_val

    df_train = df.iloc[:n_train].copy()
    df_val = df.iloc[n_train:n_train+n_val].copy()
    df_test = df.iloc[n_train+n_val:].copy()
    return df_train, df_val, df_test, (n_train, n_val, n_test)


def main():
    parser = argparse.ArgumentParser(description="Stage 0 Preprocessing for PaySim")
    parser.add_argument("--csv_path", default=r".\data\raw\Paysim.csv", help="Path to Paysim.csv")
    parser.add_argument("--out_dir", default=r".\data\processed\paysim", help="Output directory")
    parser.add_argument("--window", type=int, default=10, help="Sequence window size")
    parser.add_argument("--train_ratio", type=float, default=0.70, help="Train split ratio")
    parser.add_argument("--val_ratio", type=float, default=0.15, help="Validation split ratio")
    args = parser.parse_args()

    csv_path = args.csv_path
    out_dir = args.out_dir
    window = args.window

    ensure_dir(out_dir)

    # -----------------------
    # Load dataset
    # -----------------------
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Paysim.csv not found at: {csv_path}")

    df = pd.read_csv(csv_path)

    # Basic validation
    required_cols = {PAYSim_LABEL_COL, PAYSim_TIME_COL, PAYSim_TYPE_COL, "amount"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required PaySim columns: {missing}")

    # Sort chronologically
    df = df.sort_values(PAYSim_TIME_COL, kind="mergesort").reset_index(drop=True)

    # Label
    y_all = df[PAYSim_LABEL_COL].astype(int).values

    # Drop unstable ID columns
    drop_cols = [c for c in DROP_COLS_DEFAULT if c in df.columns]
    df_feat = df.drop(columns=drop_cols, errors="ignore")

    # Separate label from features
    df_feat = df_feat.drop(columns=[PAYSim_LABEL_COL], errors="ignore")

    # One-hot encode transaction type (PaySim-specific)
    if PAYSim_TYPE_COL in df_feat.columns:
        df_feat[PAYSim_TYPE_COL] = df_feat[PAYSim_TYPE_COL].astype(str)
        df_feat = pd.get_dummies(df_feat, columns=[PAYSim_TYPE_COL], prefix="type")

    # Fill missing values (if any) with 0 (safe default for this prototype)
    df_feat = df_feat.fillna(0)

    # Chronological split
    df_train, df_val, df_test, (n_train, n_val, n_test) = chrono_split(
        pd.concat([df_feat, pd.Series(y_all, name="__y__")], axis=1),
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio
    )

    # Extract features and labels for each split
    y_train = df_train["__y__"].astype(int).values
    y_val = df_val["__y__"].astype(int).values
    y_test = df_test["__y__"].astype(int).values

    X_train_raw = df_train.drop(columns=["__y__"]).values.astype(np.float32)
    X_val_raw = df_val.drop(columns=["__y__"]).values.astype(np.float32)
    X_test_raw = df_test.drop(columns=["__y__"]).values.astype(np.float32)

    feature_names = list(df_train.drop(columns=["__y__"]).columns)

    # Standardize numeric features using train-only statistics
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val = scaler.transform(X_val_raw).astype(np.float32)
    X_test = scaler.transform(X_test_raw).astype(np.float32)

    # Build sequences within each split (no leakage across boundaries)
    X_seq_train, y_seq_train = build_sequences(X_train, y_train, window)
    X_seq_val, y_seq_val = build_sequences(X_val, y_val, window)
    X_seq_test, y_seq_test = build_sequences(X_test, y_test, window)

    # -----------------------
    # Save outputs
    # -----------------------
    np.save(os.path.join(out_dir, "X_point_train.npy"), X_train)
    np.save(os.path.join(out_dir, "X_point_val.npy"), X_val)
    np.save(os.path.join(out_dir, "X_point_test.npy"), X_test)

    np.save(os.path.join(out_dir, "y_train.npy"), y_train)
    np.save(os.path.join(out_dir, "y_val.npy"), y_val)
    np.save(os.path.join(out_dir, "y_test.npy"), y_test)

    np.save(os.path.join(out_dir, "X_seq_train.npy"), X_seq_train)
    np.save(os.path.join(out_dir, "X_seq_val.npy"), X_seq_val)
    np.save(os.path.join(out_dir, "X_seq_test.npy"), X_seq_test)

    np.save(os.path.join(out_dir, "y_seq_train.npy"), y_seq_train)
    np.save(os.path.join(out_dir, "y_seq_val.npy"), y_seq_val)
    np.save(os.path.join(out_dir, "y_seq_test.npy"), y_seq_test)

    with open(os.path.join(out_dir, "feature_names.txt"), "w", encoding="utf-8") as f:
        for name in feature_names:
            f.write(name + "\n")

    meta = {
        "dataset": "PaySim",
        "csv_path": csv_path,
        "out_dir": out_dir,
        "window": window,
        "split": {
            "train_ratio": args.train_ratio,
            "val_ratio": args.val_ratio,
            "test_ratio": 1.0 - args.train_ratio - args.val_ratio,
            "n_train": int(n_train),
            "n_val": int(n_val),
            "n_test": int(n_test),
        },
        "fraud_rate": {
            "overall": float(np.mean(y_all)),
            "train": float(np.mean(y_train)),
            "val": float(np.mean(y_val)),
            "test": float(np.mean(y_test)),
        },
        "shapes": {
            "X_point_train": list(X_train.shape),
            "X_point_val": list(X_val.shape),
            "X_point_test": list(X_test.shape),
            "X_seq_train": list(X_seq_train.shape),
            "X_seq_val": list(X_seq_val.shape),
            "X_seq_test": list(X_seq_test.shape),
        },
    }

    with open(os.path.join(out_dir, "stage0_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # -----------------------
    # Print summaries (for logging in Chapter 4)
    # -----------------------
    print("\n=== STAGE 0 (PaySim) COMPLETE ===")
    print(f"Saved outputs to: {out_dir}")
    print(f"Window size: {window}")

    print("\n--- Split sizes (chronological) ---")
    print(f"Train: {n_train} | Val: {n_val} | Test: {n_test}")

    print("\n--- Fraud rate (mean label) ---")
    print(f"Overall: {np.mean(y_all):.6f}")
    print(f"Train  : {np.mean(y_train):.6f}")
    print(f"Val    : {np.mean(y_val):.6f}")
    print(f"Test   : {np.mean(y_test):.6f}")

    print("\n--- Point features ---")
    print(describe_array("X_train", X_train))
    print(describe_array("X_val  ", X_val))
    print(describe_array("X_test ", X_test))

    print("\n--- Sequence features ---")
    print(f"X_seq_train: {X_seq_train.shape} | y_seq_train: {y_seq_train.shape}")
    print(f"X_seq_val  : {X_seq_val.shape} | y_seq_val  : {y_seq_val.shape}")
    print(f"X_seq_test : {X_seq_test.shape} | y_seq_test : {y_seq_test.shape}")

    print("\n--- Feature count ---")
    print(f"d (features) = {X_train.shape[1]}")
    print("✅ Stage 0 PaySim preprocessing done.\n")


if __name__ == "__main__":
    main()
