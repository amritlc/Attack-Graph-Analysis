import time
from pgmpy.inference import VariableElimination


def run_exact_inference(model):
    """
    Exact inference baseline using pgmpy's Variable Elimination.
    This acts as our Junction Tree / exact baseline.
    """

    start_time = time.perf_counter()

    inference = VariableElimination(model)

    probabilities = {}

    for node in model.nodes():
        result = inference.query(variables=[node], show_progress=False)
        probabilities[node] = float(result.values[1])

    end_time = time.perf_counter()

    return probabilities, end_time - start_time