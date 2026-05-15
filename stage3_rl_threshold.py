import argparse
import os
import json
import numpy as np


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def save_array(path, arr):
    ensure_dir(os.path.dirname(path))
    np.save(path, arr)


def confusion_counts(y_true, y_pred):
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    return tp, fp, fn, tn


def reward_fn(tp, fp, fn, alpha=1.0, beta=1.0, gamma=5.0):
    """
    Cost-sensitive reward:
    - reward TP
    - penalize FP
    - penalize FN more heavily (fraud missed is costly)
    """
    return alpha * tp - beta * fp - gamma * fn


def apply_threshold(scores, tau):
    return (scores >= tau).astype(int)


def main():
    parser = argparse.ArgumentParser(description="Stage 3: RL-based Adaptive Thresholding (dataset-agnostic)")
    parser.add_argument("--base_dir", required=True, help="Processed dataset folder (contains fusion + y_seq_*)")
    parser.add_argument("--tau0", type=float, default=0.5, help="Initial static threshold")
    parser.add_argument("--batch_size", type=int, default=20000, help="Number of sequences per time-batch for RL updates")

    # Reward weights
    parser.add_argument("--alpha", type=float, default=1.0, help="TP reward weight")
    parser.add_argument("--beta", type=float, default=1.0, help="FP penalty weight")
    parser.add_argument("--gamma", type=float, default=5.0, help="FN penalty weight (higher = avoid misses)")

    # Threshold update rule
    parser.add_argument("--delta", type=float, default=0.01, help="Step size for tau updates")
    parser.add_argument("--tau_min", type=float, default=0.01)
    parser.add_argument("--tau_max", type=float, default=0.99)

    args = parser.parse_args()

    base = args.base_dir
    fusion_dir = os.path.join(base, "fusion")
    out_dir = os.path.join(base, "rl_threshold")
    ensure_dir(out_dir)

    print("\n=== STAGE 3: RL Adaptive Threshold ===")
    print("Base:", base)

    # Load fused scores
    s_val = np.load(os.path.join(fusion_dir, "s_fused_val.npy")).astype(np.float32)
    s_test = np.load(os.path.join(fusion_dir, "s_fused_test.npy")).astype(np.float32)

    # Load sequence labels
    y_val = np.load(os.path.join(base, "y_seq_val.npy")).astype(int)
    y_test = np.load(os.path.join(base, "y_seq_test.npy")).astype(int)

    assert len(s_val) == len(y_val), "Mismatch: s_val and y_val length"
    assert len(s_test) == len(y_test), "Mismatch: s_test and y_test length"

    # --- Static baseline on test ---
    yhat_static = apply_threshold(s_test, args.tau0)
    tp_s, fp_s, fn_s, tn_s = confusion_counts(y_test, yhat_static)

    # --- RL-like adaptive threshold (simple bandit control) trained on VAL ---
    # We simulate time batches and adjust tau to maximize reward.
    tau = args.tau0
    tau_hist = []
    rew_hist = []

    B = args.batch_size
    n_batches = int(np.ceil(len(s_val) / B))

    for b in range(n_batches):
        start = b * B
        end = min((b + 1) * B, len(s_val))

        s_batch = s_val[start:end]
        y_batch = y_val[start:end]

        # Evaluate reward at current tau and nearby options
        best_tau = tau
        best_rew = None

        for candidate in [tau - args.delta, tau, tau + args.delta]:
            cand = float(np.clip(candidate, args.tau_min, args.tau_max))
            yhat = apply_threshold(s_batch, cand)
            tp, fp, fn, tn = confusion_counts(y_batch, yhat)
            r = reward_fn(tp, fp, fn, alpha=args.alpha, beta=args.beta, gamma=args.gamma)
            if best_rew is None or r > best_rew:
                best_rew = r
                best_tau = cand

        tau = best_tau
        tau_hist.append(tau)
        rew_hist.append(best_rew)

    tau_hist = np.array(tau_hist, dtype=np.float32)
    rew_hist = np.array(rew_hist, dtype=np.float32)

    tau_final = float(tau_hist[-1]) if len(tau_hist) > 0 else args.tau0

    # --- Apply learned final tau to TEST ---
    yhat_adapt = apply_threshold(s_test, tau_final)
    tp_a, fp_a, fn_a, tn_a = confusion_counts(y_test, yhat_adapt)

    # Save histories
    save_array(os.path.join(out_dir, "tau_history.npy"), tau_hist)
    save_array(os.path.join(out_dir, "reward_history.npy"), rew_hist)

    # Summary
    summary = {
        "stage": "3",
        "tau0": args.tau0,
        "tau_final": tau_final,
        "batch_size": args.batch_size,
        "reward_weights": {"alpha": args.alpha, "beta": args.beta, "gamma": args.gamma},
        "update": {"delta": args.delta, "tau_min": args.tau_min, "tau_max": args.tau_max},
        "test_static": {"tp": tp_s, "fp": fp_s, "fn": fn_s, "tn": tn_s},
        "test_adaptive": {"tp": tp_a, "fp": fp_a, "fn": fn_a, "tn": tn_a},
        "val_batches": int(n_batches),
    }

    with open(os.path.join(out_dir, "stage3_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n✅ Stage 3 complete (RL Adaptive Threshold).")
    print(f"Static tau={args.tau0:.3f} | TP={tp_s} FP={fp_s} FN={fn_s} TN={tn_s}")
    print(f"Adapt  tau={tau_final:.3f} | TP={tp_a} FP={fp_a} FN={fn_a} TN={tn_a}")
    print(f"Saved to: {out_dir}")


if __name__ == "__main__":
    main()
