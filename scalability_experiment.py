import csv
import os
import statistics

from graph_generator import generate_random_bag
from bag_builder import build_bag
from jt_inference import run_exact_inference
from approx_inference import run_approx_inference
from evaluation import rmse


def main():
    sizes = [20, 50, 100, 250, 500, 1000]
    repetitions = 5
    samples = 5000

    os.makedirs("results", exist_ok=True)

    summary_rows = []
    skip_exact_for_larger_graphs = False

    print("=" * 94)
    print(
        f"{'Nodes':<8}"
        f"{'Edges':<10}"
        f"{'Exact avg(s)':<17}"
        f"{'Approx avg(s)':<18}"
        f"{'RMSE avg':<13}"
        f"{'Exact status':<18}"
    )
    print("=" * 94)

    for size in sizes:
        exact_times = []
        approx_times = []
        rmse_values = []
        edge_counts = []

        exact_failed = skip_exact_for_larger_graphs

        for repetition in range(repetitions):
            seed = 42 + repetition

            graph = generate_random_bag(
                num_nodes=size,
                max_parents=3,
                seed=seed
            )

            edge_counts.append(graph.number_of_edges())
            model = build_bag(graph)

            exact_probs = None

            # Only try exact inference while it remains feasible.
            if not exact_failed:
                try:
                    exact_probs, exact_time = run_exact_inference(model)
                    exact_times.append(exact_time)

                except (MemoryError, ValueError) as error:
                    exact_failed = True
                    skip_exact_for_larger_graphs = True

                    print(
                        f"\nExact inference stopped at {size} nodes "
                        f"during repetition {repetition + 1}: "
                        f"{type(error).__name__}"
                    )

            # Approximate inference continues for every graph.
            approx_probs, approx_time = run_approx_inference(
                model,
                samples=samples
            )

            approx_times.append(approx_time)

            # RMSE is only available when exact results exist.
            if exact_probs is not None:
                rmse_values.append(
                    rmse(exact_probs, approx_probs)
                )

        average_edges = statistics.mean(edge_counts)
        average_approx_time = statistics.mean(approx_times)

        if exact_times:
            average_exact_time = statistics.mean(exact_times)
            exact_display = f"{average_exact_time:.6f}"
        else:
            average_exact_time = None
            exact_display = "FAILED/SKIPPED"

        if rmse_values:
            average_rmse = statistics.mean(rmse_values)
            rmse_display = f"{average_rmse:.6f}"
        else:
            average_rmse = None
            rmse_display = "N/A"

        if exact_failed:
            exact_status = "FAILED/SKIPPED"
        else:
            exact_status = "SUCCESS"

        print(
            f"{size:<8}"
            f"{average_edges:<10.1f}"
            f"{exact_display:<17}"
            f"{average_approx_time:<18.6f}"
            f"{rmse_display:<13}"
            f"{exact_status:<18}"
        )

        summary_rows.append({
            "nodes": size,
            "average_edges": round(average_edges, 2),
            "exact_average_seconds": (
                round(average_exact_time, 6)
                if average_exact_time is not None
                else ""
            ),
            "approx_average_seconds": round(
                average_approx_time,
                6
            ),
            "average_rmse": (
                round(average_rmse, 6)
                if average_rmse is not None
                else ""
            ),
            "exact_status": exact_status,
            "repetitions": repetitions,
            "samples": samples
        })

    output_file = os.path.join(
        "results",
        "scalability_results.csv"
    )

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=summary_rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()