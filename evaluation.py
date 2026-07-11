import math
import time


def rmse(exact_probs, approx_probs):
    errors = [
        (exact_probs[node] - approx_probs[node]) ** 2
        for node in exact_probs
    ]
    return math.sqrt(sum(errors) / len(errors))


def timed_run(function, *args, **kwargs):
    start = time.perf_counter()
    result = function(*args, **kwargs)
    end = time.perf_counter()
    return result, end - start