# lcg_coda_tools — Development Guide

## Overview

`lcg_coda_tools` is the consolidated, OOP-first compositional data analysis toolkit for
Life Cycle Geo geochemical workflows. It replaces and deprecates:
- `clrutils` (CLR transforms, PCA, visualization, imputation)
- `data_driven_sampler` (ILR, k-center/k-means sampling, quality metrics)

**Do not pull changes from those packages.** This is the source of truth.

---

## Package Structure

```
lcg_coda_tools/
├── core/
│   ├── base.py        # CodaBase — all domain classes inherit from here
│   ├── utils.py       # shared helpers (df_anynull, get_max_max)
│   └── pipeline.py    # CodaAnalysis — master stateful pipeline
├── transforms/
│   ├── clr.py         # CLRTransformer
│   └── ilr.py         # ILRTransformer + raw ILR math functions
├── sampling/
│   └── samplers.py    # KCenterSampler + legacy sampling functions
├── metrics/
│   └── quality.py     # SampleQuality + standalone metric functions
├── visualization/
│   ├── pca_plots.py   # PCAVisualizer + matplotlib PCA functions
│   └── plotly_plots.py # annotate_loadings (plotly)
└── preprocessing/
    ├── impute.py      # DataImputer + impute_df
    └── preprop.py     # standalone preprocessing utilities
```

---

## OOP Rules

- **All public domain logic lives in a class** that inherits from `CodaBase`.
- Standalone functions are permitted as **private helpers** (`_underscore` prefix) or as
  module-level utilities in `preprocessing/preprop.py` (which is utility-style by design).
- Fitted state uses **trailing underscore** convention (sklearn style): `basis_`, `pca_`,
  `sampled_indices_`, `scores_`, `loadings_`.
- `fit()` returns `self` for chaining. `transform()` returns a DataFrame or ndarray.
  `fit_transform()` is provided on `CodaBase` as `fit(...).transform(...)`.

### CodaAnalysis (master object)

```python
obj = CodaAnalysis(df, compositional_cols=[...])
obj.fit_ilr()        # fits ILR basis from HCA; stores basis_ on self
obj.fit_clr()        # applies CLR; stores df_transformed on self
obj.sample(n=50)     # two-stage kmeans+kcenter; stores sampled_indices_
obj.evaluate()       # returns metrics dict (KS, Wasserstein)
obj.plot_pca()       # returns (fig, ax)
```

---

## Correctness Norms

1. **Preserve mathematical intent before optimizing.** If you rewrite a function, document
   the formula and cite the source (paper, textbook, or original module).
2. **Never change numerical outputs without explicit comparison to the original.**
   When rewriting, add a spot-check against the original function's output on a synthetic
   dataset before committing.
3. **Flag assumptions in code comments**, not just docstrings. If a formula assumes
   strictly positive values, closure to 1, etc. — say so in an inline comment.
4. Optimization is permitted when: the algorithm is unchanged, tests pass, and the
   change is clearly safer (e.g., broadcasting instead of a Python loop).

---

## Code Standards

- **Type hints** on all function/method signatures.
- **`logging`** — never `print()`. Use `self._log` in class methods (provided by `CodaBase`).
- **`pathlib`** over `os.path`.
- **`black`** (line-length 100) + **`ruff`** for formatting and linting.
- **NumPy arrays** over Python loops for numerical ops.
- **`dataclasses`** for structured return types when returning more than 2 named values.
- Python **3.11+** — use `X | Y` union syntax, `list[str]` etc. (no `from __future__`).

---

## Rewrite Guidance

Before rewriting any function:
1. Read the full original implementation.
2. Identify the mathematical operation(s) being performed.
3. Test the original output on a synthetic input.
4. Implement and verify the new version matches the original output.
5. Only then commit.

When refactoring legacy functions into classes:
- The raw function should still exist as a module-level private helper `_function_name`
  or standalone (if used externally).
- The class wraps it, manages state, and routes logging.

---

## Things NOT To Do

- Do **not** add project-specific configuration (lithology lists, file paths, etc.).
  That belongs in user scripts or a project-specific config file, not in this package.
- Do **not** use `print()` anywhere in the package.
- Do **not** make unsolicited refactors of working mathematical code.
- Do **not** pull updates from `clrutils` or `data_driven_sampler` — those are deprecated.
- Do **not** add `geostats_cluster` — it is experimental and lives in `data_driven_sampler`
  until it is production-ready.
- Do **not** over-comment. Only comment non-obvious logic or mathematical choices.

---

## Scientific Computing Context

This package works with geochemical compositional data (multi-element assay datasets).
Key domain concepts:
- **Compositional data**: parts sum to a constant (closure); raw analysis in Euclidean
  space is not valid. Use CLR or ILR before any ML/distance-based method.
- **CLR (Centred Log-Ratio)**: closure → log → center by row geometric mean.
- **ILR (Isometric Log-Ratio)**: project to an orthonormal basis derived from a
  Sequential Binary Partition (SBP). Basis derived from HCA (Ward linkage) or supervised
  target scoring.
- **K-center greedy**: 2-approximation to the k-center covering problem. Used for
  gap-filling after k-means medoid selection.

---

## Dependencies

Managed via `pyproject.toml`. Install with:
```bash
pip install -e .
```
Environment: micromamba preferred, Python 3.11+.
