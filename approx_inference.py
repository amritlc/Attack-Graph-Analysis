import time
from pgmpy.sampling import BayesianModelSampling


def run_approx_inference(model, samples=5000):
    """
    Approximate inference using forward sampling.
    """

    start_time = time.perf_counter()

    sampler = BayesianModelSampling(model)
    data = sampler.forward_sample(size=samples, show_progress=False)

    probabilities = {}

    for node in model.nodes():
        probabilities[node] = float(data[node].mean())

    end_time = time.perf_counter()

    return probabilities, end_time - start_time