import numpy as np
import pandas as pd
from pandas import concat
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans, kmeans_plusplus
from sklearn.metrics import pairwise_distances, pairwise_distances_argmin_min
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from lcg_coda_tools.core.base import CodaBase


# ---------------------------------------------------------------------------
# Primary sampling functions
# ---------------------------------------------------------------------------


def kmeans_representative_sampling(
    X: np.ndarray,
    k: int,
    *,
    seed: int = 0,
    return_centroids: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """
    Pick ``k`` representative points as medoids of k-means clusters.

    Each cluster's representative is the point closest (in feature space) to
    its cluster centroid.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
    k : int
        Desired number of representatives (== number of clusters).
    seed : int, default 0
        RNG seed for MiniBatchKMeans.
    return_centroids : bool, default False
        If True, also return centroid coordinates.

    Returns
    -------
    indices : np.ndarray, shape (k,)
        0-based positional (iloc-compatible) indices of selected points.
    centroids : np.ndarray, shape (k, n_features), optional
    """
    n = X.shape[0]
    if n <= k:
        out = np.arange(n)
        return (out, X.copy()) if return_centroids else out

    km = MiniBatchKMeans(
        n_clusters=k,
        random_state=seed,
        batch_size=1024,
        n_init="auto",
    ).fit(X)

    closest, _ = pairwise_distances_argmin_min(km.cluster_centers_, X)
    closest = closest.astype(int)

    if return_centroids:
        return closest, km.cluster_centers_
    return closest


def kmeans_representative_sampling_with_locked(
    X: np.ndarray,
    k: int,
    locked_indices: np.ndarray,
    *,
    seed: int = 0,
    return_centroids: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """
    Pick ``k`` NEW representative points via k-means while honoring fixed legacy indices.

    Legacy indices are additional to ``k`` — if you have 5 locked samples and want
    7 new ones, pass k=7 and expect up to 12 indices back.

    Strategy:
    1. Seed k_total = k + len(locked) centers: legacy positions first, then
       kmeans++ for the k free clusters.
    2. Fit MiniBatchKMeans with that initialization (n_init=1).
    3. Find medoids for all k_total clusters, restricting to non-legacy candidates.
    4. Union free medoids with locked_indices and deduplicate.

    Constraint model: **soft, not hard.** sklearn moves all centers during fitting.
    The medoid-exclusion step (3) is the hard guarantee that locked indices appear.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
    k : int
        Number of NEW (free) representatives.
    locked_indices : array-like of int
        0-based positional indices that must appear in the output.
    seed : int, default 0
    return_centroids : bool, default False

    Returns
    -------
    indices : np.ndarray, shape (~k + len(locked),)
        Sorted union of locked and free medoid indices.
    centroids : np.ndarray, optional
    """
    locked = np.unique(np.asarray(locked_indices, dtype=int))
    k_locked = len(locked)

    if k == 0:
        return (locked, X[locked]) if return_centroids else locked

    n = X.shape[0]
    k_total = k + k_locked
    if n <= k_total:
        out = np.arange(n)
        return (out, X.copy()) if return_centroids else out

    locked_centers = X[locked]
    free_init, _ = kmeans_plusplus(X, n_clusters=k, random_state=seed)
    full_init = np.vstack([locked_centers, free_init])

    km = MiniBatchKMeans(
        n_clusters=k_total,
        init=full_init,
        n_init=1,
        random_state=seed,
        batch_size=1024,
    ).fit(X)

    eligible_mask = np.ones(n, dtype=bool)
    eligible_mask[locked] = False
    eligible_idx = np.where(eligible_mask)[0]

    closest_in_eligible, _ = pairwise_distances_argmin_min(
        km.cluster_centers_, X[eligible_idx]
    )
    free_medoids = eligible_idx[closest_in_eligible]

    all_indices = np.unique(np.concatenate([locked, free_medoids]))

    if return_centroids:
        return all_indices, km.cluster_centers_
    return all_indices


def kcenter_greedy(
    X: np.ndarray,
    k: int,
    metric: str = "euclidean",
    *,
    seed: int = 0,
    already_selected: list[int] | np.ndarray | None = None,
    start_idx: int | None = None,
    return_dist: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """
    Greedy 2-approximation to the k-center problem with optional fixed centers.

    At each step, adds the point farthest from any already-selected center.
    Guarantees coverage radius <= 2 * OPT.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
        Should already be scaled if using Euclidean distance.
    k : int
        Total desired centers (includes ``already_selected``).
    metric : str, default 'euclidean'
        Any metric accepted by ``scipy.spatial.distance.cdist``.
    seed : int, default 0
        RNG seed used only when ``start_idx`` is randomly chosen.
    already_selected : array-like of int, optional
        Indices pre-included. They count toward ``k``.
    start_idx : int, optional
        First center when ``already_selected`` is empty; random if None.
    return_dist : bool, default False
        If True, also return the final nearest-center distance vector.

    Returns
    -------
    centers : np.ndarray, shape (k,)
        Positional indices of selected centers, in selection order.
    dists : np.ndarray, shape (n_samples,), optional
    """
    rng = np.random.default_rng(seed)
    n = X.shape[0]

    if already_selected is None:
        already_selected = []
    centers = np.unique(np.asarray(already_selected, dtype=int)).tolist()

    if len(centers) > k:
        raise ValueError(f"`already_selected` has {len(centers)} indices >= k={k}.")

    if len(centers) == 0:
        if start_idx is None:
            start_idx = int(rng.integers(n))
        centers.append(int(start_idx))

    dists = cdist(X, X[centers], metric=metric).min(axis=1)
    dists[centers] = 0.0

    while len(centers) < k:
        nxt = int(dists.argmax())
        centers.append(nxt)
        dists = np.minimum(dists, cdist(X, X[[nxt]], metric=metric).ravel())

    centers_arr = np.asarray(centers)
    if return_dist:
        return centers_arr, dists
    return centers_arr


# ---------------------------------------------------------------------------
# OOP wrapper
# ---------------------------------------------------------------------------


class KCenterSampler(CodaBase):
    """
    Two-stage sampler: k-means medoids (primary) + k-center greedy (gap-fill).

    Default split: 90% of budget via k-means, 10% via k-center greedy. The
    k-center pass fills coverage gaps left by the cluster-centroid approach.

    Parameters
    ----------
    kmeans_frac : float, default 0.9
        Fraction of ``n`` allocated to k-means medoid selection.
        Remainder goes to k-center greedy gap-fill.
    seed : int, default 0
    metric : str, default 'euclidean'
        Distance metric for ``kcenter_greedy``.
    """

    def __init__(
        self,
        kmeans_frac: float = 0.9,
        seed: int = 0,
        metric: str = "euclidean",
    ) -> None:
        self.kmeans_frac = kmeans_frac
        self.seed = seed
        self.metric = metric

    def fit(self, df: pd.DataFrame | np.ndarray, **kwargs) -> "KCenterSampler":
        """Store the feature matrix. No computation at fit time."""
        self.X_: np.ndarray = df.values if isinstance(df, pd.DataFrame) else np.asarray(df)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Pass-through. Sampling output is accessed via ``sample()``."""
        return df

    def sample(
        self,
        n: int,
        locked_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Select ``n`` representative points from the fitted feature matrix.

        Parameters
        ----------
        n : int
            Total number of points to select.
        locked_indices : np.ndarray, optional
            Pre-selected (legacy) indices that must appear in the output.
            Counted toward ``n``.

        Returns
        -------
        np.ndarray
            Sorted positional indices of the selected points.
            Stored on ``self.sampled_indices_``.
        """
        if not hasattr(self, "X_"):
            raise RuntimeError("Call fit() before sample().")

        n_kmeans = max(1, int(round(n * self.kmeans_frac)))

        if locked_indices is not None:
            km_indices = kmeans_representative_sampling_with_locked(
                self.X_, n_kmeans, locked_indices, seed=self.seed
            )
        else:
            km_indices = kmeans_representative_sampling(self.X_, n_kmeans, seed=self.seed)

        n_greedy = n - n_kmeans
        if n_greedy > 0:
            all_indices = kcenter_greedy(
                self.X_,
                n,
                metric=self.metric,
                seed=self.seed,
                already_selected=km_indices,
            )
        else:
            all_indices = km_indices

        self.sampled_indices_: np.ndarray = np.sort(all_indices)
        self._log.debug("KCenterSampler selected %d points.", len(self.sampled_indices_))
        return self.sampled_indices_


# ---------------------------------------------------------------------------
# Legacy sampling functions (kept for reference)
# ---------------------------------------------------------------------------


def k_furthest_sampling(
    df: pd.DataFrame,
    cols_data: list[str],
    n_samples: int = 10,
    k_neighbors: int = 5,
    random_seed: int = 42,
    normalize: bool = False,
) -> pd.DataFrame:
    """K-furthest sampling using local density estimation and k-center selection."""
    np.random.seed(random_seed)
    X = df[cols_data].to_numpy()
    if normalize:
        X = StandardScaler().fit_transform(X)

    n_points = X.shape[0]
    if n_samples > n_points:
        raise ValueError("n_samples cannot exceed number of points in X.")

    nbrs = NearestNeighbors(n_neighbors=k_neighbors + 1).fit(X)
    distances, _ = nbrs.kneighbors(X)
    local_density = distances[:, 1:].mean(axis=1)

    selected_indices: list[int] = []
    remaining_indices = np.arange(n_points)

    start_idx = int(np.random.choice(remaining_indices))
    selected_indices.append(start_idx)
    remaining_indices = np.delete(remaining_indices, np.where(remaining_indices == start_idx))

    for _ in range(1, n_samples):
        dists_to_selected = pairwise_distances(X[remaining_indices], X[selected_indices])
        min_dists = dists_to_selected.min(axis=1)
        best_idx = int(remaining_indices[np.argmax(min_dists)])
        selected_indices.append(best_idx)
        remaining_indices = np.delete(
            remaining_indices, np.where(remaining_indices == best_idx)
        )

    return df.iloc[selected_indices]


def density_weighted_sampling(
    df: pd.DataFrame,
    cols: list[str],
    n_samples: int = 300,
    k: int = 20,
    random_seed: int = 0,
    normalize: bool = False,
) -> pd.DataFrame:
    """Inverse-density weighted random sampling."""
    X = df[cols].to_numpy()
    if normalize:
        X = StandardScaler().fit_transform(X)

    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    dists, _ = nn.kneighbors(X)
    density = 1 / (dists[:, 1:].mean(axis=1) + 1e-9)

    weights = 1 / density
    weights /= weights.sum()

    rng = np.random.default_rng(random_seed)
    sel = rng.choice(len(df), size=n_samples, replace=False, p=weights)
    return df.iloc[sel]


def kpp_sampling(
    df: pd.DataFrame,
    cols: list[str],
    n_samples: int = 300,
    random_seed: int = 0,
    normalize: bool = False,
) -> pd.DataFrame:
    """k-means++ initialization-based sampling."""
    X = df[cols].to_numpy()
    if normalize:
        X = StandardScaler().fit_transform(X)

    _, idx = kmeans_plusplus(X, n_clusters=n_samples, random_state=random_seed, n_local_trials=None)
    return df.iloc[idx]


def kcenter_sampling(
    df: pd.DataFrame,
    cols: list[str],
    n_samples: int = 300,
    random_seed: int = 0,
    normalize: bool = False,
) -> pd.DataFrame:
    """Greedy k-center sampling (legacy interface; use ``KCenterSampler`` instead)."""
    X = df[cols].to_numpy()
    if normalize:
        X = StandardScaler().fit_transform(X)

    rng = np.random.default_rng(random_seed)
    sel = [int(rng.integers(len(X)))]
    dist = pairwise_distances(X, X[sel]).ravel()

    for _ in range(n_samples - 1):
        idx = int(dist.argmax())
        sel.append(idx)
        dist = np.minimum(dist, pairwise_distances(X, X[[idx]]).ravel())

    return df.iloc[sel]


def kmeans_representative_sampling_legacy(
    df: pd.DataFrame,
    cols_data: list[str],
    random_seed: int,
    n_samples: int = 10,
    normalize: bool = False,
) -> pd.DataFrame:
    """Legacy k-means medoid sampling returning a DataFrame slice."""
    X = df[cols_data].to_numpy()
    if normalize:
        X = StandardScaler().fit_transform(X)

    if len(df) <= n_samples:
        return df.copy()

    kmeans = MiniBatchKMeans(
        n_clusters=n_samples, random_state=random_seed, batch_size=1048, n_init="auto"
    ).fit(X)
    closest, _ = pairwise_distances_argmin_min(kmeans.cluster_centers_, X)
    return df.iloc[closest]


def cluster_entropy(X_cluster: np.ndarray, k: int = 5) -> float:
    """Mean log-mean-kNN-distance as a proxy for cluster entropy."""
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(X_cluster)
    dists, _ = nbrs.kneighbors(X_cluster)
    return float(np.mean(np.log(dists[:, 1:].mean(axis=1))))


def add_tail_samples(
    df_full: pd.DataFrame,
    df_sampled: pd.DataFrame,
    col: str,
    random_seed: int,
    pct: float = 0.02,
    n_each: int = 5,
) -> pd.DataFrame:
    """Append balanced tail samples (extreme low/high) to an existing sample."""
    df_full = df_full.copy()
    df_full["log_" + col] = np.log1p(df_full[col])

    lower_cut = df_full["log_" + col].quantile(pct)
    upper_cut = df_full["log_" + col].quantile(1 - pct)

    tail_candidates = df_full[
        (df_full["log_" + col] < lower_cut) | (df_full["log_" + col] > upper_cut)
    ]
    tail_candidates = tail_candidates.loc[~tail_candidates.index.isin(df_sampled.index)]

    lower = tail_candidates[tail_candidates["log_" + col] < lower_cut]
    upper = tail_candidates[tail_candidates["log_" + col] > upper_cut]
    n = min(n_each, len(lower), len(upper))

    return concat(
        [
            df_sampled,
            lower.sample(n=n, random_state=random_seed),
            upper.sample(n=n, random_state=random_seed),
        ]
    )


def balance_distribution(
    n_samples_to_take: int,
    srs_q_cnt: pd.Series,
    pre_alloc: pd.Series,
) -> pd.Series:
    """
    Compute per-bin sample allocations to move toward a balanced distribution.

    Parameters
    ----------
    n_samples_to_take : int
    srs_q_cnt : pd.Series
        Current sample count per bin.
    pre_alloc : pd.Series
        Fallback allocation when all bins are already at target.

    Returns
    -------
    pd.Series of int
    """
    n_sampled = srs_q_cnt.sum()
    n_bins = len(srs_q_cnt)
    target = (n_sampled + n_samples_to_take) / n_bins
    srs_needed = (target - srs_q_cnt).clip(lower=0)
    total_needed = srs_needed.sum()

    if total_needed == 0:
        srs_needed = pre_alloc.copy()
    elif total_needed <= n_samples_to_take:
        n_additional = n_samples_to_take - total_needed
        per_group = n_additional // n_bins
        n_extra = int(n_additional % n_bins)
        srs_needed += per_group
        for idx in range(n_extra):
            srs_needed.iloc[idx] += 1
    else:
        scaled = srs_needed / total_needed * n_samples_to_take
        floored = scaled.astype(int)
        remainder = n_samples_to_take - floored.sum()
        fractional = scaled - floored
        for idx in fractional.sort_values(ascending=False).index[:remainder]:
            floored[idx] += 1
        srs_needed = floored

    return srs_needed.astype(int)
