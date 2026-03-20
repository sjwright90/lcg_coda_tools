import logging
from collections import Counter
from itertools import combinations
from typing import Iterator

import numpy as np
import pandas as pd
from scipy.cluster import hierarchy
from scipy.cluster.hierarchy import fcluster
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.metrics import r2_score, roc_auc_score

from lcg_coda_tools.core.base import CodaBase

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Raw ILR math functions
# ---------------------------------------------------------------------------


def calculate_sbp_from_hca(df: pd.DataFrame) -> dict:
    """
    Derive a sequential binary partition (SBP) from hierarchical cluster analysis (HCA).

    Uses Ward linkage on pairwise Euclidean distances of the input data (rows = parts)
    to build a dendrogram, then walks the merge history to identify each split.

    Parameters
    ----------
    df : pd.DataFrame
        Rows are compositional parts; columns are samples. Index values are used
        as part labels in the returned partition.

    Returns
    -------
    dict
        ``split_index (int) -> {"Numerator": [...], "Denominator": [...]}``.
    """
    y = pdist(df.to_numpy(), metric="euclidean")
    Z = hierarchy.ward(y)
    cut_heights = Z[:, 2][::-1]
    dct_basis: dict = {}
    basis_choices = df.index.tolist()

    for idx, _ in enumerate(cut_heights):
        _start = fcluster(Z, cut_heights[idx], criterion="distance")
        _cnts = Counter(_start)
        if idx == len(cut_heights) - 1:
            _step = fcluster(Z, 0, criterion="distance")
        else:
            _step = fcluster(Z, cut_heights[idx + 1], criterion="distance")

        _diff = _start - _step
        for _clst, _cnt in _cnts.items():
            _idx_clsts = np.where(_start == _clst)[0]
            if _cnt < 2:
                continue
            if all(_diff[_idx_clsts] == 0):
                continue
            if len(set(_step[_idx_clsts])) == 1:
                continue

            idx_denom = set(np.where(_diff < 0)[0]).intersection(_idx_clsts)
            idx_num = set(_idx_clsts).difference(idx_denom)

            dct_basis[idx] = {
                "Numerator": [basis_choices[_bc] for _bc in idx_num],
                "Denominator": [basis_choices[_bc] for _bc in idx_denom],
            }
    return dct_basis


def product_power(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    """
    Compute row-wise geometric mean of selected columns.

    Equivalent to the r-th root of the product of ``columns`` values,
    where r = len(columns).

    Parameters
    ----------
    df : pd.DataFrame
    columns : list[str]

    Returns
    -------
    pd.Series
        Row-wise geometric mean.
    """
    n_feats = len(columns)
    _prod = df[columns].prod(axis=1)
    return _prod ** (1 / n_feats)


def constant_front(numerator: list, denominator: list) -> float:
    """
    Aitchison ILR scaling constant: ``sqrt((r * s) / (r + s))``.

    Ensures the ILR coordinate is an isometric projection of the simplex.

    Parameters
    ----------
    numerator : list
    denominator : list

    Returns
    -------
    float
    """
    n_num = len(numerator)
    n_den = len(denominator)
    return float(np.sqrt((n_num * n_den) / (n_num + n_den)))


def make_basis_formula(
    df: pd.DataFrame, numerator: list[str], denominator: list[str]
) -> pd.Series:
    """
    Compute a single ILR balance coordinate for a binary partition.

    ``C * ln(geometric_mean(numerator) / geometric_mean(denominator))``
    where C is the Aitchison scaling constant.

    Parameters
    ----------
    df : pd.DataFrame
        Rows = samples, columns = parts.
    numerator : list[str]
    denominator : list[str]

    Returns
    -------
    pd.Series
        ILR coordinate per sample.
    """
    _const = constant_front(numerator, denominator)
    _num = product_power(df, numerator)
    _den = product_power(df, denominator)
    return _const * np.log(_num / _den)


# ---------------------------------------------------------------------------
# Supervised SBP helpers
# ---------------------------------------------------------------------------


def _enumerate_splits(group: list) -> Iterator[tuple[list, list]]:
    """
    Yield all non-trivial binary partitions of ``group`` into (numerator, denominator).

    Fixes ``group[0]`` in the numerator to avoid yielding both ``(G+, G-)``
    and ``(G-, G+)``. For k parts yields ``2^(k-1) - 1`` unique partitions.

    Parameters
    ----------
    group : list
        Part labels. Must have length >= 2.
    """
    if len(group) < 2:
        return
    rest = group[1:]
    for r in range(len(rest)):
        for extra_num in combinations(rest, r):
            num = [group[0]] + list(extra_num)
            den = [x for x in rest if x not in extra_num]
            yield num, den


def _compute_balance_array(
    X: np.ndarray,
    num_parts: list,
    den_parts: list,
    part_idx: dict,
) -> np.ndarray:
    """
    Compute a single ILR balance directly on the raw array (rows = parts).

    Parameters
    ----------
    X : np.ndarray, shape (p, n_samples)
    num_parts, den_parts : list
    part_idx : dict
        Mapping from part label to row index in X.

    Returns
    -------
    np.ndarray, shape (n_samples,)
    """
    num_idx = [part_idx[p] for p in num_parts]
    den_idx = [part_idx[p] for p in den_parts]
    # geometric mean in log space to avoid overflow
    g_num = np.exp(np.log(X[num_idx, :]).mean(axis=0))
    g_den = np.exp(np.log(X[den_idx, :]).mean(axis=0))
    return constant_front(num_parts, den_parts) * np.log(g_num / g_den)


def _score_balance(z: np.ndarray, y: np.ndarray, scorer: str, target_type: str) -> float:
    """
    Score the predictive power of a balance ``z`` against target ``y``.

    Parameters
    ----------
    z : np.ndarray, shape (n_samples,)
    y : np.ndarray, shape (n_samples,)
    scorer : str
        ``'r2'`` | ``'spearman'`` | ``'auc'`` | ``'mutual_info'``
    target_type : str
        ``'continuous'`` | ``'categorical'`` (used only for ``'mutual_info'``).

    Returns
    -------
    float
        Higher = more predictive.
    """
    if scorer == "r2":
        return float(r2_score(y, z))
    elif scorer == "spearman":
        r, _ = spearmanr(z, y)
        return float(r**2)
    elif scorer == "auc":
        try:
            return float(roc_auc_score(y, z))
        except ValueError:
            return 0.0
    elif scorer == "mutual_info":
        x = z.reshape(-1, 1)
        n = len(y)
        if target_type == "categorical":
            mi = mutual_info_classif(x, y, discrete_features=False, random_state=0)[0]
        else:
            mi = mutual_info_regression(x, y, random_state=0)[0]
        return float(mi / np.log(n)) if n > 1 else 0.0
    else:
        raise ValueError(
            f"Unknown scorer '{scorer}'. Choose 'r2', 'spearman', 'auc', or 'mutual_info'."
        )


def calculate_sbp_from_target(
    df: pd.DataFrame,
    y: np.ndarray,
    scorer: str = "r2",
    target_type: str = "continuous",
) -> dict:
    """
    Derive a SBP by greedily splitting parts to maximise predictive power vs a target.

    At each node, exhaustively evaluates all ``2^(k-1) - 1`` binary partitions.
    The split whose balance best predicts ``y`` is accepted; recursion continues
    into each child group until group size reaches 1.

    Output index follows pre-order DFS (index 0 = root / most informative split),
    matching the convention of :func:`calculate_sbp_from_hca`.

    Parameters
    ----------
    df : pd.DataFrame
        Rows = parts, columns = samples. All values must be strictly positive.
    y : np.ndarray, shape (n_samples,)
        Target variable aligned with ``df`` columns.
    scorer : str
        ``'r2'`` (default) | ``'spearman'`` | ``'auc'`` | ``'mutual_info'``
    target_type : str
        ``'continuous'`` (default) | ``'categorical'`` (for ``mutual_info`` only).

    Returns
    -------
    dict
        Same structure as :func:`calculate_sbp_from_hca`. Drop-in compatible
        with :func:`make_basis_formula`.

    Notes
    -----
    Complexity: O(sum_nodes 2^k_node * n). Feasible for p <= 20 parts;
    slow above p ~ 25.
    Zeros: all values must be strictly positive (log is applied internally).
    """
    parts = df.index.tolist()
    X = df.to_numpy()  # (p, n_samples)
    part_idx = {p: i for i, p in enumerate(parts)}

    dct_basis: dict = {}
    counter = [0]

    def _recurse(group: list) -> None:
        if len(group) < 2:
            return
        best_score = -np.inf
        best_num: list = []
        best_den: list = []
        for num, den in _enumerate_splits(group):
            z = _compute_balance_array(X, num, den, part_idx)
            if z.shape[0] != y.shape[0]:
                raise ValueError(
                    f"Sample size mismatch: balance has {z.shape[0]} but target has {y.shape[0]}."
                )
            score = _score_balance(z, y, scorer, target_type)
            if score > best_score:
                best_score = score
                best_num, best_den = num, den

        dct_basis[counter[0]] = {"Numerator": best_num, "Denominator": best_den}
        counter[0] += 1
        _recurse(best_num)
        _recurse(best_den)

    _recurse(parts)
    return dct_basis


# ---------------------------------------------------------------------------
# OOP wrapper
# ---------------------------------------------------------------------------


class ILRTransformer(CodaBase):
    """
    Isometric Log-Ratio (ILR) transformer.

    Fits a Sequential Binary Partition (SBP) either from HCA (unsupervised)
    or by greedy target scoring (supervised), then applies the resulting
    ILR balances to a sample × parts DataFrame.

    Parameters
    ----------
    method : str
        ``'hca'`` (default) — Ward-linkage HCA determines the SBP.
        ``'target'`` — greedy supervised SBP; requires ``y`` in ``fit()``.
    scorer : str, default 'r2'
        Scoring function for supervised mode. Ignored for ``'hca'``.
    target_type : str, default 'continuous'
        Used only with ``scorer='mutual_info'`` in supervised mode.

    Notes
    -----
    ``fit()`` expects a DataFrame with **rows = parts, columns = samples**.
    ``transform()`` expects a DataFrame with **rows = samples, columns = parts**
    (standard orientation). See :func:`calculate_sbp_from_hca` for details.
    """

    def __init__(
        self,
        method: str = "hca",
        scorer: str = "r2",
        target_type: str = "continuous",
    ) -> None:
        self.method = method
        self.scorer = scorer
        self.target_type = target_type

    def fit(
        self,
        df: pd.DataFrame,
        y: np.ndarray | None = None,
        **kwargs,
    ) -> "ILRTransformer":
        """
        Fit the SBP from ``df`` (rows = parts, columns = samples).

        Parameters
        ----------
        df : pd.DataFrame
            Compositional data, rows = parts.
        y : np.ndarray, optional
            Required when ``method='target'``.
        """
        if self.method == "hca":
            self.basis_: dict = calculate_sbp_from_hca(df)
        elif self.method == "target":
            if y is None:
                raise ValueError("y is required for method='target'.")
            self.basis_ = calculate_sbp_from_target(
                df, y, scorer=self.scorer, target_type=self.target_type, **kwargs
            )
        else:
            raise ValueError(f"Unknown method '{self.method}'. Choose 'hca' or 'target'.")
        self._log.debug("ILRTransformer fitted: %d balances.", len(self.basis_))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the fitted SBP to produce ILR coordinates.

        Parameters
        ----------
        df : pd.DataFrame
            Rows = samples, columns = parts (standard orientation).

        Returns
        -------
        pd.DataFrame
            Shape (n_samples, n_balances). Columns: ``ILR0``, ``ILR1``, ...
        """
        if not hasattr(self, "basis_"):
            raise RuntimeError("Call fit() before transform().")
        coords = {
            f"ILR{i}": make_basis_formula(df, v["Numerator"], v["Denominator"])
            for i, v in self.basis_.items()
        }
        return pd.DataFrame(coords, index=df.index)
