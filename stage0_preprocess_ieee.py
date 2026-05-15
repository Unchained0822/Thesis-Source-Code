import argparse
import os
import json
import numpy as np
import pandas as pd


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_npy(out_dir: str, name: str, arr: np.ndarray):
    ensure_dir(out_dir)
    np.save(os.path.join(out_dir, name), arr)


def zscore_fit(X: np.ndarray):
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma[sigma < 1e-12] = 1.0
    return mu, sigma


def zscore_transform(X: np.ndarray, mu: np.ndarray, sigma: np.ndarray):
    return (X - mu) / sigma


def make_sequences(X: np.ndarray, y: np.ndarray, window: int):
    """
    Sliding windows:
      X_seq[i] = X[i : i+window]
      y_seq[i] = y[i+window-1]  (label of last item in window)
    """
    n = len(X)
    if n < window:
        raise ValueError(f"Not enough rows to build sequences: n={n}, window={window}")

    # Efficient sliding window view
    X_seq = np.lib.stride_tricks.sliding_window_view(X, (window, X.shape[1]))[:, 0, :, :]
    y_seq = y[window - 1:]
    return X_seq.astype(np.float32), y_seq.astype(int)


def main():
    p = argparse.ArgumentParser(description="Stage 0 (IEEE-CIS): Preprocessing & Sequence Construction")
    p.add_argument("--csv_path", required=True, help="Merged IEEE-CIS train CSV (Transaction + Identity merged)")
    p.add_argument("--out_dir", default=r".\data\processed\ieee", help="Output folder for processed arrays")
    p.add_argument("--window", type=int, default=10, help="Sequence window size")
    p.add_argument("--train_ratio", type=float, default=0.70)
    p.add_argument("--val_ratio", type=float, default=0.15)
    p.add_argument("--max_categories", type=int, default=50, help="Max unique categories per categorical column")
    args = p.parse_args()

    print("\n=== STAGE 0 (IEEE-CIS) START ===")
    print("csv_path:", args.csv_path)
    print("out_dir :", args.out_dir)
    print("window  :", args.window)

    df = pd.read_csv(args.csv_path)

    # Basic required columns
    required = {"TransactionDT", "isFraud"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required IEEE-CIS columns: {missing}")

    # Sort chronologically
    df = df.sort_values("TransactionDT").reset_index(drop=True)

    # Label
    y = df["isFraud"].astype(int).values

    # -----------------------------
    # Feature building (IEEE-CIS)
    # -----------------------------
    # 1) Numeric columns
    num_df = df.select_dtypes(include=[np.number]).copy()

    # Remove leakage / non-feature columns
    drop_cols = [c for c in ["isFraud"] if c in num_df.columns]
    num_df = num_df.drop(columns=drop_cols, errors="ignore")

    # Keep TransactionDT as a feature? Usually YES for timing patterns.
    # We'll keep it since it can help model temporal behavior.
    # If you want to remove it later, just drop it here.

    # Fill numeric NaNs with train medians later (fit on train)
    # But to split first, we keep NaNs temporarily.

    # 2) Categorical columns (object dtype)
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()

    # IEEE has some categorical columns like ProductCD, card4, card6, M1..M9, DeviceType, etc.
    # We'll one-hot encode but cap high-cardinality columns to avoid explosion.
    cat_frames = []
    used_cat_cols = []

    for col in cat_cols:
        # Skip extremely high-cardinality columns (TransactionID shouldn't be object here, but safety)
        vc = df[col].value_counts(dropna=True)
        if len(vc) == 0:
            continue

        # If too many unique values, we keep only top-N and group the rest as "__OTHER__"
        if len(vc) > args.max_categories:
            top_vals = set(vc.head(args.max_categories).index.tolist())
            series = df[col].fillna("__MISSING__").apply(lambda x: x if x in top_vals else "__OTHER__")
        else:
            series = df[col].fillna("__MISSING__")

        oh = pd.get_dummies(series, prefix=col)
        cat_frames.append(oh)
        used_cat_cols.append(col)

    if cat_frames:
        cat_oh = pd.concat(cat_frames, axis=1)
        X_df = pd.concat([num_df, cat_oh], axis=1)
    else:
        X_df = num_df

    feature_names = X_df.columns.tolist()
    X = X_df.values.astype(np.float32)

    print("Rows:", len(df))
    print("Features (pre-impute/pre-scale):", X.shape[1])
    print("Categorical columns used:", len(used_cat_cols))

    # -----------------------------
    # Chronological split (70/15/15)
    # -----------------------------
    n = len(X)
    n_train = int(n * args.train_ratio)
    n_val = int(n * args.val_ratio)
    n_test = n - n_train - n_val

    X_train = X[:n_train]
    y_train = y[:n_train]

    X_val = X[n_train:n_train + n_val]
    y_val = y[n_train:n_train + n_val]

    X_test = X[n_train + n_val:]
    y_test = y[n_train + n_val:]

    # -----------------------------
    # Impute numeric NaNs (fit on train)
    # -----------------------------
    # Since X includes one-hot columns (0/1) which have no NaN,
    # NaNs only come from numeric columns originally.
    # We'll impute each feature column with train median.
    train_medians = np.nanmedian(X_train, axis=0)
    # Replace NaN medians (all-NaN columns) with 0
    train_medians = np.where(np.isnan(train_medians), 0.0, train_medians)

    def impute(X_in):
        X_out = X_in.copy()
        nan_mask = np.isnan(X_out)
        if nan_mask.any():
            X_out[nan_mask] = np.take(train_medians, np.where(nan_mask)[1])
        return X_out

    X_train = impute(X_train)
    X_val = impute(X_val)
    X_test = impute(X_test)

    # -----------------------------
    # Z-score scaling (fit on train)
    # -----------------------------
    mu, sigma = zscore_fit(X_train)

    X_train_s = zscore_transform(X_train, mu, sigma).astype(np.float32)
    X_val_s = zscore_transform(X_val, mu, sigma).astype(np.float32)
    X_test_s = zscore_transform(X_test, mu, sigma).astype(np.float32)

    # -----------------------------
    # Build sequences (window)
    # -----------------------------
    X_seq_train, y_seq_train = make_sequences(X_train_s, y_train, args.window)
    X_seq_val, y_seq_val = make_sequences(X_val_s, y_val, args.window)
    X_seq_test, y_seq_test = make_sequences(X_test_s, y_test, args.window)

    # -----------------------------
    # Save outputs
    # -----------------------------
    out = args.out_dir
    ensure_dir(out)

    save_npy(out, "X_point_train.npy", X_train_s)
    save_npy(out, "X_point_val.npy", X_val_s)
    save_npy(out, "X_point_test.npy", X_test_s)

    save_npy(out, "y_train.npy", y_train.astype(int))
    save_npy(out, "y_val.npy", y_val.astype(int))
    save_npy(out, "y_test.npy", y_test.astype(int))

    save_npy(out, "X_seq_train.npy", X_seq_train)
    save_npy(out, "X_seq_val.npy", X_seq_val)
    save_npy(out, "X_seq_test.npy", X_seq_test)

    save_npy(out, "y_seq_train.npy", y_seq_train)
    save_npy(out, "y_seq_val.npy", y_seq_val)
    save_npy(out, "y_seq_test.npy", y_seq_test)

    meta = {
        "dataset": "ieee-cis",
        "window": args.window,
        "splits": {"train": int(n_train), "val": int(n_val), "test": int(n_test)},
        "fraud_rate": {
            "overall": float(y.mean()),
            "train": float(y_train.mean()),
            "val": float(y_val.mean()),
            "test": float(y_test.mean()),
        },
        "feature_count": int(X.shape[1]),
        "num_feature_count": int(num_df.shape[1]),
        "cat_columns_used": used_cat_cols,
        "max_categories_per_col": int(args.max_categories),
        "scaler": {
            "mu_mean": float(mu.mean()),
            "sigma_mean": float(sigma.mean()),
        },
    }

    with open(os.path.join(out, "stage0_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # -----------------------------
    # Print summary
    # -----------------------------
    print("\n=== STAGE 0 (IEEE-CIS) COMPLETE ===")
    print("Saved outputs to:", out)
    print("Window size:", args.window)

    print("\n--- Split sizes (chronological) ---")
    print(f"Train: {n_train} | Val: {n_val} | Test: {n_test}")

    print("\n--- Fraud rate (mean label) ---")
    print(f"Overall: {y.mean():.6f}")
    print(f"Train  : {y_train.mean():.6f}")
    print(f"Val    : {y_val.mean():.6f}")
    print(f"Test   : {y_test.mean():.6f}")

    print("\n--- Point features ---")
    print(f"X_train: shape={X_train_s.shape} min={X_train_s.min():.6f} max={X_train_s.max():.6f} mean={X_train_s.mean():.6f}")
    print(f"X_val  : shape={X_val_s.shape} min={X_val_s.min():.6f} max={X_val_s.max():.6f} mean={X_val_s.mean():.6f}")
    print(f"X_test : shape={X_test_s.shape} min={X_test_s.min():.6f} max={X_test_s.max():.6f} mean={X_test_s.mean():.6f}")

    print("\n--- Sequence features ---")
    print(f"X_seq_train: {X_seq_train.shape} | y_seq_train: {y_seq_train.shape}")
    print(f"X_seq_val  : {X_seq_val.shape} | y_seq_val  : {y_seq_val.shape}")
    print(f"X_seq_test : {X_seq_test.shape} | y_seq_test : {y_seq_test.shape}")

    print("\n--- Feature count ---")
    print(f"d (features) = {X.shape[1]}")

    print("✅ Stage 0 IEEE-CIS preprocessing done.\n")


if __name__ == "__main__":
    main()
