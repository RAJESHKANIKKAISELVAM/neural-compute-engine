"""Generate a Markdown summary from saved nanosecond samples."""

import json
from pathlib import Path

import numpy as np


def summarize(values, batch):
    times = np.asarray(values, dtype=float)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or times.min() <= 0:
        raise ValueError("Expected positive timing samples")
    median, p95, p99 = np.percentile(times, [50, 95, 99]) / 1000
    return median, p95, p99, batch * 1e9 / times.mean()


def render(report):
    cfg = report["config"]
    lines = [
        "# Local CPU inference results", "",
        f"{report['cpu']} on {report['os']}. {report['compiler']} with "
        f"`{report['flags']}`. Python {report['python']}, NumPy {report['numpy']}.", "",
        f"Engine base commit `{report['base_commit'][:12]}`. "
        f"Batch {cfg['batch_size']}, seed {cfg['seed']}, MNIST test indices {report['image_ids']}. "
        f"{cfg['warmup']} warm-ups and {cfg['iterations']:,} timed calls per path.", "",
        "## Inference",
        "",
        "| Model | Path | Median µs | P95 µs | P99 µs | Images/s |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    detail = ["", "## Isolated operations", "",
              "| Model | Operation | Median µs | P95 µs | P99 µs |",
              "| --- | --- | ---: | ---: | ---: |"]
    memory = ["", "## Memory", "",
              "| Model | Parameters | Weights and biases KiB | Estimated peak intermediates KiB "
              "| Native process peak MiB |",
              "| --- | ---: | ---: | ---: | ---: |"]
    comparisons = []
    for kind, data in report["models"].items():
        name = kind.upper()
        stats = {}
        for key, values in data["samples_ns"].items():
            if len(values) != cfg["iterations"]:
                raise ValueError("Sample count differs from config")
            stats[key] = summarize(values, cfg["batch_size"])
            median, p95, p99, ips = stats[key]
            row = f"| {name} | {key} | {median:.2f} | {p95:.2f} | {p99:.2f} |"
            if key in ("native", "numpy", "python_native"):
                lines.append(row + f" {ips:,.0f} |")
            else:
                detail.append(row)
        ratio = stats["numpy"][0] / stats["native"][0]
        comparisons.append(f"- {name} NumPy median divided by C++ median was {ratio:.2f}×.")
        m = data["memory"]
        memory.append(f"| {name} | {m['parameters']:,} | {m['parameter_bytes']/1024:.2f} "
                      f"| {m['peak_intermediate_bytes_estimate']/1024:.2f} "
                      f"| {m['native_process_peak_bytes']/2**20:.2f} |")
    return "\n".join(lines + [""] + comparisons + detail + memory + [
        "", "These measurements cover a repeated in-memory batch on this host. "
        "Throughput uses total timed duration. Intermediate bytes are calculated from "
        "tensor lifetimes. Process peaks include the native runtime and measurement buffers.",
        "", "See [benchmark methodology](../docs/benchmarking.md) for timing boundaries."
    ]) + "\n"


if __name__ == "__main__":
    data = json.loads(Path("artifacts/benchmark.json").read_text(encoding="utf8"))
    result = render(data)
    Path("artifacts/benchmark.md").write_text(result, encoding="utf8")
    print("Wrote artifacts/benchmark.md")
