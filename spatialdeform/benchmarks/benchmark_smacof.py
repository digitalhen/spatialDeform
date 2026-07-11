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
    parser.add_argument("--backend", choices=("both", "python", "rust"), default="both")
    parser.add_argument(
        "--weights", choices=("uniform", "gaussian"), default="gaussian"
    )
    args = parser.parse_args()
    if not rust_available():
        raise SystemExit("Install the Rust extra: uv sync --extra rust")

    rng = np.random.default_rng(7)
    geographic = rng.normal(size=(args.nodes, 2))
    geographic_distances = np.linalg.norm(
        geographic[:, np.newaxis, :] - geographic[np.newaxis, :, :], axis=2
    )
    target = geographic_distances * 1.15
    weights = (
        None if args.weights == "uniform" else np.exp(-0.1 * geographic_distances**2)
    )
    options = {
        "pair_weights": weights,
        "coordinate_weights": 0.1,
        "max_iter": args.iterations,
        "tol": None,
    }

    backends = ("python", "rust") if args.backend == "both" else (args.backend,)
    for backend in backends:
        spatial_smacof(target, geographic, backend=backend, **options)
    timings = {backend: [] for backend in backends}
    results = {}
    for _ in range(args.repeats):
        for backend in backends:
            started = perf_counter()
            results[backend], _ = spatial_smacof(
                target, geographic, backend=backend, **options
            )
            timings[backend].append(perf_counter() - started)

    print(f"nodes={args.nodes} iterations={args.iterations}")
    print(f"weights={args.weights}")
    print(f"repeats={args.repeats}")
    for backend in backends:
        print(f"{backend}_median={median(timings[backend]):.6f}s")
    if args.backend == "both":
        python_time = median(timings["python"])
        rust_time = median(timings["rust"])
        maximum_error = float(np.max(np.abs(results["python"] - results["rust"])))
        print(f"speedup={python_time / rust_time:.2f}x")
        print(f"maximum_error={maximum_error:.3e}")


if __name__ == "__main__":
    main()
