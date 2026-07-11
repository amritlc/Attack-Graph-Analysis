import csv
import os
import statistics

from approx_inference import run_approx_inference
from bag_builder import build_bag
from evaluation import rmse
from graph_generator import generate_random_bag
from jt_inference import run_exact_inference


def main():
    number_of_nodes = 100
    sample_sizes = [500, 1000, 2500, 5000, 10000]
    repetitions = 5

    os.makedirs("results", exist_ok=True)

    graph = generate_random_bag(
        num_nodes=number_of_nodes,
        max_parents=3,
        seed=42
    )

    model = build_bag(graph)

    print("Model valid:", model.check_model())

    exact_probabilities, exact_time = run_exact_inference(model)

    print(f"Exact inference time: {exact_time:.6f} seconds\n")

    print("=" * 70)
    print(
        f"{'Samples':<12}"
        f"{'Approx avg(s)':<18}"
        f"{'Runtime SD':<15}"
        f"{'RMSE avg':<15}"
        f"{'RMSE SD':<12}"
    )
    print("=" * 70)

    rows = []

    for sample_size in sample_sizes:
        runtimes = []
        errors = []

        for repetition in range(repetitions):
            approximate_probabilities, runtime = run_approx_inference(
                model,
                samples=sample_size
            )

            error = rmse(
                exact_probabilities,
                approximate_probabilities
            )

            runtimes.append(runtime)
            errors.append(error)

        average_runtime = statistics.mean(runtimes)
        runtime_sd = statistics.stdev(runtimes)

        average_rmse = statistics.mean(errors)
        rmse_sd = statistics.stdev(errors)

        print(
            f"{sample_size:<12}"
            f"{average_runtime:<18.6f}"
            f"{runtime_sd:<15.6f}"
            f"{average_rmse:<15.6f}"
            f"{rmse_sd:<12.6f}"
        )

        rows.append({
            "samples": sample_size,
            "average_runtime_seconds": round(average_runtime, 6),
            "runtime_standard_deviation": round(runtime_sd, 6),
            "average_rmse": round(average_rmse, 6),
            "rmse_standard_deviation": round(rmse_sd, 6),
            "nodes": number_of_nodes,
            "repetitions": repetitions
        })

    output_file = os.path.join(
        "results",
        "sample_size_results.csv"
    )

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()