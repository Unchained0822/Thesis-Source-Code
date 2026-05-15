import argparse
import os
from dataclasses import dataclass
from typing import Tuple, List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class Stage0Outputs:
    X_point_train: np.ndarray
    X_point_val: np.ndarray
    X_point_test: np.ndarray
    X_seq_train: np.ndarray
    X_seq_val: np.ndarray
    X_seq_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]


def make_sequences(X: np.ndarray, y: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert point vectors into sliding-window sequences.
    X: (N, d) -> X_seq: (N-window+1, window, d)
    y_seq aligns with the label of the LAST element in each window.
    """
    if window < 2:
        raise ValueError("window must be >= 2 for sequence construction.")

    N, d = X.shape
    if N < window:
        raise ValueError(f"Not enough samples ({N}) to build sequences of window={window}.")

    X_seq = np.zeros((N - window + 1, window, d), dtype=np.float32)
    y_seq = np.zeros((N - window + 1,), dtype=y.dtype)

    for i in range(N - window + 1):
        X_seq[i] = X[i:i + window]
        y_seq[i] = y[i + window - 1]

    return X_seq, y_seq


def split_data_stratified(
    X: np.ndarray, y: np.ndarray, train=0.70, val=0.15, test=0.15, seed=42
):
    """
    Stratified split so fraud ratio stays similar in train/val/test.
    """
    if abs((train + val + test) - 1.0) > 1e-6:
        raise ValueError("train+val+test must sum to 1.0")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=(1 - train), random_state=seed, stratify=y
    )

    val_ratio_of_temp = val / (val + test)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=(1 - val_ratio_of_temp), random_state=seed, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def stage0_creditcard(raw_path: str, out_dir: str, window: int, seed: int = 42) -> Stage0Outputs:
    """
    Stage 0 for Kaggle Credit Card Fraud dataset.
    Expected columns:
      - Features: Time, V1..V28, Amount
      - Label: Class
    """
    df = pd.read_csv(raw_path)

    if "Class" not in df.columns:
        raise ValueError("Expected column 'Class' not found. Check your CSV file.")

    y = df["Class"].astype(int).values
    X_df = df.drop(columns=["Class"])

    # Ensure numeric
    X_df = X_df.apply(pd.to_numeric, errors="coerce")
    if X_df.isna().any().any():
        # For this dataset, NaNs are not expected; we fill just in case
        X_df = X_df.fillna(X_df.median(numeric_only=True))

    feature_names = list(X_df.columns)
    X = X_df.values.astype(np.float32)

    # Split 70/15/15
    X_train, X_val, X_test, y_train, y_val, y_test = split_data_stratified(X, y, seed=seed)

    # Z-score scaling using TRAIN statistics only
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    # Sequence construction (window n)
    X_seq_train, y_seq_train = make_sequences(X_train_scaled, y_train, window=window)
    X_seq_val, y_seq_val = make_sequences(X_val_scaled, y_val, window=window)
    X_seq_test, y_seq_test = make_sequences(X_test_scaled, y_test, window=window)

    # Save outputs
    os.makedirs(out_dir, exist_ok=True)

    np.save(os.path.join(out_dir, "X_point_train.npy"), X_train_scaled)
    np.save(os.path.join(out_dir, "X_point_val.npy"), X_val_scaled)
    np.save(os.path.join(out_dir, "X_point_test.npy"), X_test_scaled)

    np.save(os.path.join(out_dir, "X_seq_train.npy"), X_seq_train)
    np.save(os.path.join(out_dir, "X_seq_val.npy"), X_seq_val)
    np.save(os.path.join(out_dir, "X_seq_test.npy"), X_seq_test)

    np.save(os.path.join(out_dir, "y_train.npy"), y_train)
    np.save(os.path.join(out_dir, "y_val.npy"), y_val)
    np.save(os.path.join(out_dir, "y_test.npy"), y_test)

    # Save scaler parameters (for reproducibility)
    np.save(os.path.join(out_dir, "scaler_mean.npy"), scaler.mean_.astype(np.float32))
    np.save(os.path.join(out_dir, "scaler_scale.npy"), scaler.scale_.astype(np.float32))

    # Note: sequence labels y_seq_* are not used to train the autoencoder (unsupervised),
    # but we keep them available for later evaluation.
    np.save(os.path.join(out_dir, "y_seq_train.npy"), y_seq_train)
    np.save(os.path.join(out_dir, "y_seq_val.npy"), y_seq_val)
    np.save(os.path.join(out_dir, "y_seq_test.npy"), y_seq_test)

    return Stage0Outputs(
        X_point_train=X_train_scaled,
        X_point_val=X_val_scaled,
        X_point_test=X_test_scaled,
        X_seq_train=X_seq_train,
        X_seq_val=X_seq_val,
        X_seq_test=X_seq_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        feature_names=feature_names,
    )


def main():
    parser = argparse.ArgumentParser(description="Stage 0: Preprocessing & Sequence Construction")
    parser.add_argument("--dataset", type=str, default="creditcard", choices=["creditcard"])
    parser.add_argument("--raw_path", type=str, required=True, help="Path to raw dataset CSV")
    parser.add_argument("--out_dir", type=str, required=True, help="Output folder for processed .npy files")
    parser.add_argument("--window", type=int, default=10, help="Sequence length n (sliding window)")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.dataset == "creditcard":
        outputs = stage0_creditcard(args.raw_path, args.out_dir, args.window, seed=args.seed)

        print("✅ Stage 0 complete (Credit Card Fraud).")
        print(f"Features (d): {len(outputs.feature_names)}")
        print(f"Point train shape: {outputs.X_point_train.shape}")
        print(f"Point val shape:   {outputs.X_point_val.shape}")
        print(f"Point test shape:  {outputs.X_point_test.shape}")
        print(f"Seq train shape:   {outputs.X_seq_train.shape}")
        print(f"Seq val shape:     {outputs.X_seq_val.shape}")
        print(f"Seq test shape:    {outputs.X_seq_test.shape}")
        print(f"Fraud rate train:  {outputs.y_train.mean():.6f}")
        print(f"Saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
