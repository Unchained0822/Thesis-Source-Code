import argparse
import os
import numpy as np
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description="Plot RL threshold and reward history")
    parser.add_argument("--rl_dir", type=str, required=True, help="Folder containing tau_history.npy and reward_history.npy")
    parser.add_argument("--out_dir", type=str, default="outputs", help="Where to save plots")
    args = parser.parse_args()

    tau_history = np.load(os.path.join(args.rl_dir, "tau_history.npy"))
    reward_history = np.load(os.path.join(args.rl_dir, "reward_history.npy"))

    os.makedirs(args.out_dir, exist_ok=True)

    # Plot 1: Threshold over time
    plt.figure()
    plt.plot(tau_history)
    plt.title("Adaptive Threshold (tau) Over Time")
    plt.xlabel("Time batch index")
    plt.ylabel("Threshold tau")
    plt.grid(True)
    tau_path = os.path.join(args.out_dir, "tau_history.png")
    plt.savefig(tau_path, dpi=200)
    plt.close()

    # Plot 2: Reward over time
    plt.figure()
    plt.plot(reward_history)
    plt.title("Reward Over Time")
    plt.xlabel("Time batch index")
    plt.ylabel("Reward")
    plt.grid(True)
    reward_path = os.path.join(args.out_dir, "reward_history.png")
    plt.savefig(reward_path, dpi=200)
    plt.close()

    print("✅ Plots saved:")
    print(tau_path)
    print(reward_path)


if __name__ == "__main__":
    main()
