import time

from pgmpy.factors.discrete import State
from pgmpy.inference import VariableElimination
from pgmpy.sampling import BayesianModelSampling


def run_exact_dynamic_inference(model, evidence):
    """
    Compute exact posterior compromise probabilities given evidence.

    Example:
        evidence = {50: 1}

    State 1 means compromised.
    """

    start_time = time.perf_counter()
    inference = VariableElimination(model)

    probabilities = {}

    for node in model.nodes():
        if node in evidence:
            probabilities[node] = float(evidence[node])
            continue

        result = inference.query(
            variables=[node],
            evidence=evidence,
            show_progress=False
        )

        probabilities[node] = float(result.values[1])

    runtime = time.perf_counter() - start_time

    return probabilities, runtime


def run_approx_dynamic_inference(
    model,
    evidence,
    samples=5000,
    seed=42
):
    """
    Estimate posterior compromise probabilities using
    likelihood-weighted sampling.
    """

    start_time = time.perf_counter()

    sampler = BayesianModelSampling(model)

    # State requires positional arguments in this pgmpy version.
    evidence_states = [
        State(node, value)
        for node, value in evidence.items()
    ]

    sample_data = sampler.likelihood_weighted_sample(
        evidence=evidence_states,
        size=samples,
        seed=seed,
        show_progress=False
    )

    if "_weight" not in sample_data.columns:
        raise ValueError(
            "The likelihood-weighted samples do not contain "
            "the required '_weight' column."
        )

    weights = sample_data["_weight"].astype(float)
    total_weight = float(weights.sum())

    if total_weight <= 0:
        raise ValueError(
            "Sampling produced zero total weight."
        )

    probabilities = {}

    for node in model.nodes():
        if node in evidence:
            probabilities[node] = float(evidence[node])
            continue

        compromised_mask = sample_data[node] == 1

        compromised_weight = float(
            weights[compromised_mask].sum()
        )

        probabilities[node] = (
            compromised_weight / total_weight
        )

    runtime = time.perf_counter() - start_time

    return probabilities, runtime