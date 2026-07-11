import os

import matplotlib.pyplot as plt
import pandas as pd


def main():
    input_file = os.path.join(
        "results",
        "scalability_results.csv"
    )

    output_directory = "results"
    os.makedirs(output_directory, exist_ok=True)

    data = pd.read_csv(input_file)

    # Convert blank exact and RMSE values into missing values.
    data["exact_average_seconds"] = pd.to_numeric(
        data["exact_average_seconds"],
        errors="coerce"
    )

    data["average_rmse"] = pd.to_numeric(
        data["average_rmse"],
        errors="coerce"
    )

    # ---------------------------------------------------------
    # Plot 1: Runtime versus graph size
    # ---------------------------------------------------------
    plt.figure(figsize=(8, 5))

    plt.plot(
        data["nodes"],
        data["exact_average_seconds"],
        marker="o",
        label="Exact inference"
    )

    plt.plot(
        data["nodes"],
        data["approx_average_seconds"],
        marker="o",
        label="Approximate inference"
    )

    plt.xlabel("Number of nodes")
    plt.ylabel("Average runtime (seconds)")
    plt.title("Inference runtime versus Bayesian attack graph size")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    runtime_file = os.path.join(
        output_directory,
        "runtime_vs_nodes.png"
    )

    plt.savefig(runtime_file, dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # Plot 2: Approximate inference scalability
    # ---------------------------------------------------------
    plt.figure(figsize=(8, 5))

    plt.plot(
        data["nodes"],
        data["approx_average_seconds"],
        marker="o"
    )

    plt.xlabel("Number of nodes")
    plt.ylabel("Average runtime (seconds)")
    plt.title("Approximate inference scalability")
    plt.grid(True)
    plt.tight_layout()

    scalability_file = os.path.join(
        output_directory,
        "approximate_scalability.png"
    )

    plt.savefig(scalability_file, dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # Plot 3: RMSE versus graph size
    # ---------------------------------------------------------
    rmse_data = data.dropna(subset=["average_rmse"])

    plt.figure(figsize=(8, 5))

    plt.plot(
        rmse_data["nodes"],
        rmse_data["average_rmse"],
        marker="o"
    )

    plt.xlabel("Number of nodes")
    plt.ylabel("Average RMSE")
    plt.title("Approximate inference accuracy")
    plt.grid(True)
    plt.tight_layout()

    rmse_file = os.path.join(
        output_directory,
        "rmse_vs_nodes.png"
    )

    plt.savefig(rmse_file, dpi=300)
    plt.close()

    print("Graphs created successfully:")
    print(runtime_file)
    print(scalability_file)
    print(rmse_file)


if __name__ == "__main__":
    main()