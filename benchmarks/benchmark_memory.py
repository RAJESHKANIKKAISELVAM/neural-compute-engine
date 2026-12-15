"""Logical tensor payloads for the two sequential MNIST graphs."""


def memory(kind, params, batch, peak_bytes):
    width = params["b1"].size
    # Each operator creates its output before releasing its input.
    stages = {
        "mlp": [784, width, width],
        "cnn": [144 * width, 144 * width, 36 * width, 36 * width],
    }[kind]
    live = max(a + b for a, b in zip(stages, stages[1:]))
    return {
        "parameters": sum(a.size for a in params.values()),
        "parameter_bytes": sum(a.nbytes for a in params.values()),
        "peak_intermediate_bytes_estimate": live * batch * 4,
        "native_process_peak_bytes": peak_bytes,
    }
