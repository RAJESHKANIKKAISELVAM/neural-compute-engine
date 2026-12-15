import numpy as np
import pytest

from benchmarks.benchmark_memory import memory
from benchmarks.generate_report import summarize
from neural_compute_engine.models import initialize


def test_throughput_uses_mean_elapsed_and_batch_size():
    median, p95, p99, ips = summarize([1000, 2000, 9000], 2)
    assert median == 2
    assert median < p95 < p99 <= 9
    assert ips == 500000
    with pytest.raises(ValueError):
        summarize([0], 1)


@pytest.mark.parametrize("kind,width,params,live", [
    ("mlp", 64, 50890, 848), ("cnn", 8, 3098, 2304)
])
def test_payload_counts(kind, width, params, live):
    weights = initialize(kind, width, np.random.default_rng(42))
    result = memory(kind, weights, 3, 123456)
    assert result["parameters"] == params
    assert result["parameter_bytes"] == params * 4
    assert result["peak_intermediate_bytes_estimate"] == 3 * live * 4
    assert result["native_process_peak_bytes"] == 123456
