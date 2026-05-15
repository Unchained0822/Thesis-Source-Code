import argparse
import os
import json
import time
import numpy as np
from sklearn.ensemble import IsolationForest
import joblib


def save_array(path: str, arr: np.ndarray):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, arr)


def stats(arr: np.ndarray):
    return {
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
    }


def main():
    parser = argparse.ArgumentParser(description="Stage 1A: Isolation Forest scoring (dataset-agnostic)")
    parser.add_argument("--in_dir", type=str, required=True, help="Folder containing Stage 0 .npy outputs")
    parser.add_argument("--out_dir", type=str, required=True, help="Folder to save Isolation Forest scores")

    # Core IF params
    parser.add_argument("--n_estimators", type=int, default=200)
    parser.add_argument(
        "--max_samples",
        type=str,
        default="256",
        help="Option C default: subsampling per tree. Use '256', '1024', or 'auto'.",
    )
    parser.add_argument(
        "--contamination",
        type=str,
        default="auto",
        help="Use 'auto' or a float string like '0.001'. For extreme imbalance, 'auto' is safer.",
    )
    parser.add_argument("--random_state", type=int, default=42)

    # Save model artifact
    parser.add_argument("--save_model", action="store_true", help="Save fitted IsolationForest model to out_dir")

    args = parser.parse_args()

    # Load point-level data from Stage 0
    X_train_path = os.path.join(args.in_dir, "X_point_train.npy")
    X_val_path = os.path.join(args.in_dir, "X_point_val.npy")
    X_test_path = os.path.join(args.in_dir, "X_point_test.npy")

    for p in [X_train_path, X_val_path, X_test_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing required Stage 0 file: {p}")

    X_train = np.load(X_train_path)
    X_val = np.load(X_val_path)
    X_test = np.load(X_test_path)

    # Parse max_samples
    if args.max_samples.lower() == "auto":
        max_samples = "auto"
    else:
        max_samples = int(args.max_samples)

    # Parse contamination
    if args.contamination.lower() == "auto":
        contamination = "auto"
    else:
        contamination = float(args.contamination)

    os.makedirs(args.out_dir, exist_ok=True)

    print("\n=== STAGE 1A: Isolation Forest (dataset-agnostic) ===")
    print(f"in_dir : {args.in_dir}")
    print(f"out_dir: {args.out_dir}")
    print(f"X_train: {X_train.shape}, dtype={X_train.dtype}")
    print(f"X_val  : {X_val.shape}, dtype={X_val.dtype}")
    print(f"X_test : {X_test.shape}, dtype={X_test.dtype}")
    print(f"Params : n_estimators={args.n_estimators}, max_samples={max_samples}, contamination={contamination}")

    # Train Isolation Forest (unsupervised)
    model = IsolationForest(
        n_estimators=args.n_estimators,
        max_samples=max_samples,
        contamination=contamination,
        random_state=args.random_state,
        n_jobs=-1,
    )

    t0 = time.time()
    model.fit(X_train)
    t1 = time.time()

    # Score samples:
    # score_samples: higher = more normal, lower = more anomalous
    # Convert to anomaly score: higher = more anomalous
    s_train = (-model.score_samples(X_train)).astype(np.float32)
    s_val = (-model.score_samples(X_val)).astype(np.float32)
    s_test = (-model.score_samples(X_test)).astype(np.float32)

    # Save scores
    save_array(os.path.join(args.out_dir, "s_if_train.npy"), s_train)
    save_array(os.path.join(args.out_dir, "s_if_val.npy"), s_val)
    save_array(os.path.join(args.out_dir, "s_if_test.npy"), s_test)

    # Optional: save model
    if args.save_model:
        joblib.dump(model, os.path.join(args.out_dir, "iforest_model.joblib"))

    # Save metadata for logging / Chapter 4
    meta = {
        "stage": "1A",
        "model": "IsolationForest",
        "fit_seconds": float(t1 - t0),
        "params": {
            "n_estimators": args.n_estimators,
            "max_samples": max_samples,
            "contamination": contamination,
            "random_state": args.random_state,
        },
        "scores": {
            "train": stats(s_train),
            "val": stats(s_val),
            "test": stats(s_test),
        },
        "shapes": {
            "X_train": list(X_train.shape),
            "X_val": list(X_val.shape),
            "X_test": list(X_test.shape),
        },
    }
    with open(os.path.join(args.out_dir, "stage1A_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # Print summary
    print("\n✅ Stage 1A complete (Isolation Forest).")
    print(f"Training time: {meta['fit_seconds']:.2f} seconds")
    print(f"Train scores: min={s_train.min():.6f}, max={s_train.max():.6f}, mean={s_train.mean():.6f}, std={s_train.std():.6f}")
    print(f"Val scores:   min={s_val.min():.6f}, max={s_val.max():.6f}, mean={s_val.mean():.6f}, std={s_val.std():.6f}")
    print(f"Test scores:  min={s_test.min():.6f}, max={s_test.max():.6f}, mean={s_test.mean():.6f}, std={s_test.std():.6f}")
    print(f"Saved to: {args.out_dir}")
    if args.save_model:
        print(f"Saved model: {os.path.join(args.out_dir, 'iforest_model.joblib')}")


if __name__ == "__main__":
    main()
