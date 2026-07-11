import os

import matplotlib.pyplot as plt
import pandas as pd


def main():
    input_file = os.path.join(
        "results",
        "sample_size_results.csv"
    )

    data = pd.read_csv(input_file)

    os.makedirs("results", exist_ok=True)

    # Plot 1: Sample size versus runtime
    plt.figure(figsize=(8, 5))

    plt.plot(
        data["samples"],
        data["average_runtime_seconds"],
        marker="o"
    )

    plt.xlabel("Number of samples")
    plt.ylabel("Average runtime (seconds)")
    plt.title("Approximate inference runtime versus sample size")
    plt.grid(True)
    plt.tight_layout()

    runtime_file = os.path.join(
        "results",
        "sample_size_runtime.png"
    )

    plt.savefig(runtime_file, dpi=300)
    plt.close()

    # Plot 2: Sample size versus RMSE
    plt.figure(figsize=(8, 5))

    plt.plot(
        data["samples"],
        data["average_rmse"],
        marker="o"
    )

    plt.xlabel("Number of samples")
    plt.ylabel("Average RMSE")
    plt.title("Approximate inference accuracy versus sample size")
    plt.grid(True)
    plt.tight_layout()

    rmse_file = os.path.join(
        "results",
        "sample_size_rmse.png"
    )

    plt.savefig(rmse_file, dpi=300)
    plt.close()

    print("Graphs created successfully:")
    print(runtime_file)
    print(rmse_file)


if __name__ == "__main__":
    main()