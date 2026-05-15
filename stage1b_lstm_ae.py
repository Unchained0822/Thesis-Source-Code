import argparse
import os
import time
import numpy as np

# TensorFlow / Keras
import tensorflow as tf
from tensorflow.keras import layers, Model


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_array(path: str, arr: np.ndarray):
    ensure_dir(os.path.dirname(path))
    np.save(path, arr)


def set_seeds(seed: int = 42):
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_lstm_autoencoder(seq_len: int, n_feat: int, latent_dim: int = 32, lstm_units: int = 64) -> Model:
    """
    Simple LSTM Autoencoder:
      Encoder: LSTM -> Dense(latent)
      Decoder: RepeatVector -> LSTM(return_sequences) -> TimeDistributed(Dense(n_feat))
    """
    inp = layers.Input(shape=(seq_len, n_feat), name="input_seq")
    x = layers.LSTM(lstm_units, name="encoder_lstm")(inp)
    z = layers.Dense(latent_dim, activation=None, name="latent")(x)

    x = layers.RepeatVector(seq_len, name="repeat")(z)
    x = layers.LSTM(lstm_units, return_sequences=True, name="decoder_lstm")(x)
    out = layers.TimeDistributed(layers.Dense(n_feat), name="recon")(x)

    model = Model(inp, out, name="LSTM_Autoencoder")
    return model


def compute_reconstruction_errors_in_chunks(model: Model, X_mm: np.ndarray, batch_size: int, chunk_size: int = 4096):
    """
    Memory-safe scoring:
    - X_mm is a memmap array with shape (N, seq_len, n_feat)
    - We iterate in chunks, copy chunk into RAM, predict, compute MSE per sequence
    Returns: errors (float32) of shape (N,)
    """
    N = X_mm.shape[0]
    errs = np.empty((N,), dtype=np.float32)

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)

        # Copy only this chunk into RAM
        X_chunk = np.array(X_mm[start:end], dtype=np.float32)

        # Predict reconstruction
        X_hat = model.predict(X_chunk, batch_size=batch_size, verbose=0)

        # MSE per sequence: mean over time and features
        mse = np.mean((X_chunk - X_hat) ** 2, axis=(1, 2)).astype(np.float32)
        errs[start:end] = mse

    return errs


def summarize(arr: np.ndarray):
    return {
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
    }


def main():
    p = argparse.ArgumentParser(description="Stage 1B: LSTM Autoencoder scoring (memory-safe, dataset-agnostic)")
    p.add_argument("--in_dir", required=True, help="Folder containing Stage 0 .npy outputs (X_seq_*.npy)")
    p.add_argument("--out_dir", required=True, help="Folder to save LSTM-AE model and reconstruction errors")

    # Training params
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--learning_rate", type=float, default=1e-3)
    p.add_argument("--latent_dim", type=int, default=32)
    p.add_argument("--lstm_units", type=int, default=64)

    # Subset controls (important for huge datasets like IEEE/PaySim)
    p.add_argument("--train_subset", type=int, default=500000, help="How many sequences to train on (random sample)")
    p.add_argument("--val_subset", type=int, default=50000, help="How many sequences to validate on (random sample)")
    p.add_argument("--seed", type=int, default=42)

    # Scoring chunk size (RAM safety)
    p.add_argument("--score_chunk", type=int, default=4096, help="Chunk size for reconstruction scoring")
    args = p.parse_args()

    set_seeds(args.seed)
    ensure_dir(args.out_dir)

    print("\n=== STAGE 1B: LSTM Autoencoder (dataset-agnostic, memory-safe) ===")
    print(f"in_dir : {args.in_dir}")
    print(f"out_dir: {args.out_dir}")

    # Load memmaps (DO NOT load full arrays into RAM)
    X_train_mm = np.load(os.path.join(args.in_dir, "X_seq_train.npy"), mmap_mode="r")
    X_val_mm = np.load(os.path.join(args.in_dir, "X_seq_val.npy"), mmap_mode="r")
    X_test_mm = np.load(os.path.join(args.in_dir, "X_seq_test.npy"), mmap_mode="r")

    print(f"X_seq_train: {X_train_mm.shape} dtype={X_train_mm.dtype}")
    print(f"X_seq_val  : {X_val_mm.shape} dtype={X_val_mm.dtype}")
    print(f"X_seq_test : {X_test_mm.shape} dtype={X_test_mm.dtype}")

    seq_len = int(X_train_mm.shape[1])
    n_feat = int(X_train_mm.shape[2])
    print(f"Model: seq_len={seq_len}, n_feat={n_feat}, latent_dim={args.latent_dim}")

    # -----------------------------
    # Build training/validation subsets
    # -----------------------------
    n_train = X_train_mm.shape[0]
    n_val = X_val_mm.shape[0]

    train_n = min(args.train_subset, n_train)
    val_n = min(args.val_subset, n_val)

    train_idx = np.random.choice(n_train, size=train_n, replace=False) if train_n < n_train else np.arange(n_train)
    val_idx = np.random.choice(n_val, size=val_n, replace=False) if val_n < n_val else np.arange(n_val)

    # Materialize subsets into RAM as float32
    X_train_sub = np.array(X_train_mm[train_idx], dtype=np.float32)
    X_val_sub = np.array(X_val_mm[val_idx], dtype=np.float32)

    print(f"Training subset: {train_n}")
    print(f"Validation subset: {val_n}")
    print(f"Using X_train_sub: {X_train_sub.shape}")
    print(f"Using X_val_sub  : {X_val_sub.shape}")

    # -----------------------------
    # Build and train model
    # -----------------------------
    model = build_lstm_autoencoder(seq_len=seq_len, n_feat=n_feat, latent_dim=args.latent_dim, lstm_units=args.lstm_units)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="mse"
    )

    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
    ]

    t0 = time.time()
    history = model.fit(
        X_train_sub, X_train_sub,
        validation_data=(X_val_sub, X_val_sub),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
        shuffle=True
    )
    train_time = time.time() - t0

    # Save model
    model_path = os.path.join(args.out_dir, "lstm_ae_model.keras")
    model.save(model_path)

    # -----------------------------
    # Score reconstruction errors on FULL train/val/test (chunked)
    # -----------------------------
    print("\nScoring reconstruction errors (chunked, memory-safe)...")
    e_train = compute_reconstruction_errors_in_chunks(
        model, X_train_mm, batch_size=args.batch_size, chunk_size=args.score_chunk
    )
    e_val = compute_reconstruction_errors_in_chunks(
        model, X_val_mm, batch_size=args.batch_size, chunk_size=args.score_chunk
    )
    e_test = compute_reconstruction_errors_in_chunks(
        model, X_test_mm, batch_size=args.batch_size, chunk_size=args.score_chunk
    )

    # Save errors
    save_array(os.path.join(args.out_dir, "e_ae_train.npy"), e_train)
    save_array(os.path.join(args.out_dir, "e_ae_val.npy"), e_val)
    save_array(os.path.join(args.out_dir, "e_ae_test.npy"), e_test)

    # Save training meta
    meta = {
        "seq_len": seq_len,
        "n_feat": n_feat,
        "latent_dim": args.latent_dim,
        "lstm_units": args.lstm_units,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "train_subset": int(train_n),
        "val_subset": int(val_n),
        "train_time_sec": float(train_time),
        "best_val_loss": float(np.min(history.history.get("val_loss", [np.nan]))),
    }
    with open(os.path.join(args.out_dir, "stage1b_meta.json"), "w", encoding="utf-8") as f:
        import json
        json.dump(meta, f, indent=2)

    # Print summaries
    print("\n✅ Stage 1B complete (LSTM-AE).")
    print(f"Training time: {train_time:.2f} seconds")
    print("Train error:", summarize(e_train))
    print("Val error  :", summarize(e_val))
    print("Test error :", summarize(e_test))
    print(f"Saved to: {args.out_dir}")
    print(f"Saved model: {model_path}\n")


if __name__ == "__main__":
    main()