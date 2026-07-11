"""Compare the optional Rust kernel with the NumPy/SciPy fallback."""

from __future__ import annotations

import argparse
from statistics import median
from time import perf_counter

import numpy as np

from spatialdeform import rust_available, spatial_smacof


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=int, default=1_000)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if not rust_available():
        raise SystemExit("Install the Rust extra: uv sync --extra rust")

    rng = np.random.default_rng(7)
    geographic = rng.normal(size=(args.nodes, 2))
    geographic_distances = np.linalg.norm(
        geographic[:, np.newaxis, :] - geographic[np.newaxis, :, :], axis=2
    )
    target = geographic_distances * 1.15
    weights = np.exp(-0.1 * geographic_distances**2)
    options = {
        "pair_weights": weights,
        "coordinate_weights": 0.1,
        "max_iter": args.iterations,
        "tol": None,
    }

    for backend in ("python", "rust"):
        spatial_smacof(target, geographic, backend=backend, **options)
    timings = {"python": [], "rust": []}
    results = {}
    for _ in range(args.repeats):
        for backend in ("python", "rust"):
            started = perf_counter()
            results[backend], _ = spatial_smacof(
                target, geographic, backend=backend, **options
            )
            timings[backend].append(perf_counter() - started)

    python_time = median(timings["python"])
    rust_time = median(timings["rust"])

    maximum_error = float(np.max(np.abs(results["python"] - results["rust"])))
    print(f"nodes={args.nodes} iterations={args.iterations}")
    print(f"repeats={args.repeats}")
    print(f"python_median={python_time:.6f}s")
    print(f"rust_median={rust_time:.6f}s")
    print(f"speedup={python_time / rust_time:.2f}x")
    print(f"maximum_error={maximum_error:.3e}")


if __name__ == "__main__":
    main()
