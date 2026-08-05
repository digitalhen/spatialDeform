# Contributing to SpatialDeform

Thank you for helping improve SpatialDeform. Contributions may include bug
fixes, tests, documentation, examples, performance work, and carefully scoped
API proposals.

## Development setup

Fork and clone the repository, then install the package and development tools:

```bash
git clone https://github.com/<your-user>/dynamic-street-network.git
cd dynamic-street-network/spatialdeform
uv sync --dev --group docs
```

Create a focused branch before making changes. Keep unrelated refactors out of
the same pull request so the behavior change remains easy to review.

## Repository layout

```text
spatialdeform/
├── src/spatialdeform/   # library code
├── tests/               # unit and integration tests
├── docs/                # documentation site
├── examples/            # small runnable scripts
└── notebooks/           # annotated, end-to-end experiments
```

## Quality checks

Run these commands from `spatialdeform/` before opening a pull request:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest --cov=spatialdeform --cov-report=term-missing
uv run --group docs mkdocs build --strict
uv build --no-sources
```

The test suite must maintain at least 90% line coverage. Add tests alongside
every behavior change, including invalid input and failure paths when relevant.
Keep tests grouped by responsibility: estimator behavior, cost handling,
geometry, graph utilities, embedding backends, and the SMACOF solver.

## Documentation and examples

- Use plain language and define specialist terms at first use.
- Keep public API docstrings in NumPy style.
- Add short examples for new user-facing behavior.
- Do not commit downloaded datasets, credentials, caches, or generated output.
- Before committing a notebook, restart its kernel and run all cells in order.
- Notebook sections should state their purpose, inputs, output, interpretation,
  and important limitations.

The NYC Taxi notebook needs the Kaggle competition `train.csv`. Follow
`spatialdeform/notebooks/data/README.md`; never add that dataset to Git.

## Pull requests

A pull request should explain:

1. what changed and why;
2. any API or numerical-behavior impact;
3. how the change was validated;
4. any limitations or follow-up work.

Small, reviewable commits are welcome, but the final branch should be coherent.
Formatting-only changes should not obscure numerical or behavioral changes.

## Reporting bugs

Include the SpatialDeform and Python versions, dependency versions, input CRS,
geometry types, topology columns, complete traceback, and a minimal
non-sensitive reproducer whenever possible.

## Releases

Maintainers update the version in both `pyproject.toml` and
`src/spatialdeform/__init__.py`, run all quality and artifact checks, then push a
tag named `spatialdeform-v<version>`. The release workflow publishes through
PyPI Trusted Publishing.
