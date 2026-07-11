from graph_generator import generate_random_bag
from bag_builder import build_bag
from jt_inference import run_exact_inference
from approx_inference import run_approx_inference
from evaluation import rmse


def main():
    sizes = [20, 50, 100, 250, 500, 1000]

    print("=" * 85)
    print(f"{'Nodes':<8}{'Edges':<8}{'Exact(s)':<15}{'Approx(s)':<15}{'RMSE':<10}")
    print("=" * 85)

    for size in sizes:
        graph = generate_random_bag(size)
        model = build_bag(graph)

        try:
            exact_probs, exact_time = run_exact_inference(model)
        except Exception as e:
            exact_probs = None
            exact_time = None
            print(f"\nExact inference failed for {size} nodes: {type(e).__name__}")

        approx_probs, approx_time = run_approx_inference(
            model,
            samples=5000
        )

        if exact_probs is not None:
            error = rmse(exact_probs, approx_probs)
            exact_display = f"{exact_time:.6f}"
            rmse_display = f"{error:.6f}"
        else:
            exact_display = "FAILED"
            rmse_display = "N/A"

        print(
            f"{size:<8}"
            f"{graph.number_of_edges():<8}"
            f"{exact_display:<15}"
            f"{approx_time:<15.6f}"
            f"{rmse_display:<10}"
        )


if __name__ == "__main__":
    main()