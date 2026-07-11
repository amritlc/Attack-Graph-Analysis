from approx_inference import run_approx_inference
from bag_builder import build_bag
from dynamic_inference import (
    run_approx_dynamic_inference,
    run_exact_dynamic_inference
)
from evaluation import rmse
from graph_generator import generate_random_bag
from jt_inference import run_exact_inference


def main():
    number_of_nodes = 100
    samples = 5000

    graph = generate_random_bag(
        num_nodes=number_of_nodes,
        max_parents=3,
        seed=42
    )

    model = build_bag(graph)

    # Select a non-root node near the middle of the graph.
    evidence_node = number_of_nodes // 2
    evidence = {evidence_node: 1}

    print("Model valid:", model.check_model())
    print(
        f"Observed evidence: Node {evidence_node} "
        "is compromised."
    )

    # Static analysis: no evidence
    static_exact, static_exact_time = run_exact_inference(model)

    static_approx, static_approx_time = run_approx_inference(
        model,
        samples=samples
    )

    # Dynamic analysis: evidence included
    dynamic_exact, dynamic_exact_time = (
        run_exact_dynamic_inference(
            model,
            evidence=evidence
        )
    )

    dynamic_approx, dynamic_approx_time = (
        run_approx_dynamic_inference(
            model,
            evidence=evidence,
            samples=samples,
            seed=42
        )
    )

    static_error = rmse(
        static_exact,
        static_approx
    )

    dynamic_error = rmse(
        dynamic_exact,
        dynamic_approx
    )

    print("\nStatic analysis")
    print(
        f"Exact time:       "
        f"{static_exact_time:.6f} seconds"
    )
    print(
        f"Approximate time: "
        f"{static_approx_time:.6f} seconds"
    )
    print(f"RMSE:             {static_error:.6f}")

    print("\nDynamic analysis")
    print(
        f"Exact time:       "
        f"{dynamic_exact_time:.6f} seconds"
    )
    print(
        f"Approximate time: "
        f"{dynamic_approx_time:.6f} seconds"
    )
    print(f"RMSE:             {dynamic_error:.6f}")

    print("\nSelected probability changes")
    print("Node | Static exact | Dynamic exact | Change")
    print("-" * 49)

    probability_changes = []

    for node in model.nodes():
        change = dynamic_exact[node] - static_exact[node]

        probability_changes.append(
            (
                abs(change),
                node,
                static_exact[node],
                dynamic_exact[node],
                change
            )
        )

    probability_changes.sort(reverse=True)

    for _, node, static_prob, dynamic_prob, change in (
        probability_changes[:10]
    ):
        print(
            f"{node:>4} | "
            f"{static_prob:>12.4f} | "
            f"{dynamic_prob:>13.4f} | "
            f"{change:>+7.4f}"
        )


if __name__ == "__main__":
    main()