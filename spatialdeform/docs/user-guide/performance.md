# Performance and scaling

SpatialDeform uses NumPy and SciPy for shortest paths, pairwise distances, and
the constrained SMACOF iterations. Runtime is driven primarily by the number
of graph nodes, not by the number of vertices used to draw each street.

## Complexity boundary

- The all-pairs dissimilarity matrix requires \(O(n^2)\) memory.
- Pairwise stress and majorization require \(O(n^2)\) work per iteration.
- Uniform pair weights use a diagonal-minus-rank-one solve that is linear per
  iteration after pairwise work.
- Non-uniform weights require one dense \(O(n^3)\) Cholesky factorization,
  followed by \(O(n^2)\) work per iteration.

A full embedding of a very large street graph is therefore rarely appropriate.
Use a representative connected subnetwork or a stable landmark set, then apply
the learned displacement field to the detailed line geometry.

## Practical tuning

1. Start with `spatial_weight="uniform"` and a few hundred to roughly one
   thousand graph nodes.
2. Use `max_iter` between 100 and 300, then inspect `n_iter_` to see whether the
   solver reached the limit.
3. Increase `geo_weight` if the map becomes unreadable; decrease it if travel
   cost differences are visually suppressed.
4. Reuse `scale_` across temporal scenarios so uniform slowdown remains visible.
5. Track `normalized_stress_` and mean node displacement together. Neither
   diagnostic is sufficient on its own.

## Measure your workload

Performance depends on node count, pair weighting, BLAS implementation, and the
number of solver iterations. Benchmark the same topology and hyperparameters
that you expect to use in production, and record peak memory as well as runtime.
Generated benchmark data and outputs should remain outside version control.
