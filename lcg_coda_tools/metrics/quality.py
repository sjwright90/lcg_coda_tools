import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

from lcg_coda_tools.core.base import CodaBase

logger = logging.getLogger(__name__)

_RANDOMSTATE = 42


# ---------------------------------------------------------------------------
# Standalone metric functions
# ---------------------------------------------------------------------------


def plot_ecdf(
    df_full: pd.DataFrame,
    df_subset: pd.DataFrame,
    col: str,
    log: bool = False,
    normalize: bool = False,
    **kwargs,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot ECDF comparison between a full dataset and a sampled subset.

    Parameters
    ----------
    df_full : pd.DataFrame
    df_subset : pd.DataFrame
    col : str
        Column to plot.
    log : bool, default False
        Apply log transform before plotting.
    normalize : bool, default False
        Standardize values before plotting.
    **kwargs
        ``c_subset``, ``c_full``, ``label_subset``, ``label_full``, ``ax``.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes.
    """
    _kwargs: dict = {
        "c_subset": "blue",
        "c_full": "orange",
        "label_subset": "SAMPLED",
        "label_full": "FULL",
    }
    _kwargs.update(kwargs)

    if len(df_subset) > len(df_full):
        raise ValueError("Subset cannot be larger than full dataset for ECDF comparison.")

    fnc_apply = np.log if log else lambda x: x
    srs_subset = df_subset[col].apply(fnc_apply)
    srs_full = df_full[col].apply(fnc_apply)

    if normalize:
        scaler = StandardScaler()
        srs_subset = scaler.fit_transform(srs_subset.to_numpy().reshape(-1, 1)).flatten()
        srs_full = scaler.transform(srs_full.to_numpy().reshape(-1, 1)).flatten()
    else:
        srs_subset = srs_subset.to_numpy()
        srs_full = srs_full.to_numpy()

    if not _kwargs.get("ax", False):
        fig, ax = plt.subplots(figsize=(8, 4))
    else:
        ax = _kwargs["ax"]
        fig = ax.get_figure()

    sns.ecdfplot(srs_subset, label=_kwargs["label_subset"], color=_kwargs["c_subset"], ax=ax)
    sns.ecdfplot(srs_full, label=_kwargs["label_full"], color=_kwargs["c_full"], ax=ax)

    title = "ECDF of " + col
    if normalize:
        title += " (normalized)"
    if log:
        title += " (log transformed)"
    ax.set_title(title)
    ax.set_xlabel(col)
    ax.set_ylabel("ECDF")
    ax.legend()
    return fig, ax


def calc_ks_wasserstein(
    df_full: pd.DataFrame,
    df_subset: pd.DataFrame,
    col: str,
    log: bool = False,
    normalize: bool = False,
) -> tuple[float, float, float]:
    """
    Kolmogorov-Smirnov statistic and Wasserstein distance between two distributions.

    Parameters
    ----------
    df_full : pd.DataFrame
    df_subset : pd.DataFrame
    col : str
    log : bool, default False
    normalize : bool, default False

    Returns
    -------
    ks_stat : float
    ks_p : float
    w_dist : float
    """
    if len(df_subset) > len(df_full):
        raise ValueError("Subset cannot be larger than full dataset for KS/Wasserstein.")

    fnc_apply = np.log if log else lambda x: x
    srs_subset = df_subset[col].apply(fnc_apply)
    srs_full = df_full[col].apply(fnc_apply)

    if normalize:
        scaler = StandardScaler()
        srs_subset = scaler.fit_transform(srs_subset.to_numpy().reshape(-1, 1)).flatten()
        srs_full = scaler.transform(srs_full.to_numpy().reshape(-1, 1)).flatten()
    else:
        srs_subset = srs_subset.to_numpy()
        srs_full = srs_full.to_numpy()

    ks_stat, ks_p = ks_2samp(srs_subset, srs_full)
    w_dist = wasserstein_distance(srs_subset, srs_full)
    return ks_stat, ks_p, w_dist


def pca_reconstruction_error(
    X_full: np.ndarray,
    X_sample: np.ndarray,
    n_components: int | None = None,
    scale: bool = True,
    random_state: int = _RANDOMSTATE,
    verbose: bool = True,
) -> tuple[float, float]:
    """
    PCA reconstruction error: fit PCA on the sample, project and reconstruct the full set.

    Parameters
    ----------
    X_full : np.ndarray
    X_sample : np.ndarray
    n_components : int, optional
        Defaults to min(n_features_sample, n_features_full).
    scale : bool, default True
        Standardize features before PCA (scaler fit on sample, applied to full).
    random_state : int, default 42
    verbose : bool, default True
        If True, logs the PCA configuration at INFO level.

    Returns
    -------
    mse : float
        Mean squared error of reconstruction.
    explained : float
        Total variance explained by the PCA components.
    """
    if scale:
        scaler = StandardScaler()
        X_sample = scaler.fit_transform(X_sample)
        X_full = scaler.transform(X_full)
    if n_components is None:
        n_components = min(X_sample.shape[1], X_full.shape[1])

    if verbose:
        logger.info(
            "PCA reconstruction: random_state=%d, n_components=%d", random_state, n_components
        )

    pca = PCA(n_components=n_components, random_state=random_state)
    pca.fit(X_sample)

    X_full_transformed = pca.transform(X_full)
    X_reconstructed = pca.inverse_transform(X_full_transformed)

    mse = mean_squared_error(X_full, X_reconstructed)
    explained = float(np.sum(pca.explained_variance_ratio_))
    return mse, explained


def cluster_variance_coverage(X_full: np.ndarray, X_sampled: np.ndarray) -> float:
    """
    Variance coverage ratio: sum(var(sampled)) / sum(var(full)).

    Parameters
    ----------
    X_full : np.ndarray
    X_sampled : np.ndarray

    Returns
    -------
    float
    """
    return float(np.var(X_sampled, axis=0).sum() / np.var(X_full, axis=0).sum())


def calculate_max_radius(X_full_std: np.ndarray, X_sampled_std: np.ndarray) -> float:
    """
    Maximum distance from any full-dataset point to its nearest sampled point.

    Parameters
    ----------
    X_full_std : np.ndarray
        Standardized full dataset.
    X_sampled_std : np.ndarray
        Standardized sampled subset.

    Returns
    -------
    float
        The k-center covering radius of the sample.
    """
    nearest = cdist(X_full_std, X_sampled_std, metric="euclidean").min(axis=1)
    return float(nearest.max())


# ---------------------------------------------------------------------------
# OOP wrapper
# ---------------------------------------------------------------------------


class SampleQuality(CodaBase):
    """
    Evaluate representativeness of a sampled subset against a full dataset.

    ``fit()`` stores the reference (full) dataset. ``evaluate()`` computes
    KS statistic and Wasserstein distance for each requested column.

    Parameters
    ----------
    log : bool, default False
        Apply log transform to values before computing statistics.
    normalize : bool, default False
        Standardize values before computing statistics.
    """

    def __init__(self, log: bool = False, normalize: bool = False) -> None:
        self.log = log
        self.normalize = normalize

    def fit(self, df: pd.DataFrame, **kwargs) -> "SampleQuality":
        """Store the reference (full) dataset."""
        self.df_full_: pd.DataFrame = df
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Pass-through. Use ``evaluate()`` for metric computation."""
        return df

    def evaluate(
        self,
        df_sample: pd.DataFrame,
        cols: list[str],
    ) -> dict[str, dict[str, float]]:
        """
        Compute KS and Wasserstein metrics for each column.

        Parameters
        ----------
        df_sample : pd.DataFrame
        cols : list[str]

        Returns
        -------
        dict
            ``{col: {"ks_stat": float, "ks_p": float, "wasserstein": float}}``
        """
        if not hasattr(self, "df_full_"):
            raise RuntimeError("Call fit() before evaluate().")
        results: dict[str, dict[str, float]] = {}
        for col in cols:
            ks_stat, ks_p, w_dist = calc_ks_wasserstein(
                self.df_full_, df_sample, col, log=self.log, normalize=self.normalize
            )
            results[col] = {"ks_stat": ks_stat, "ks_p": ks_p, "wasserstein": w_dist}
            self._log.debug(
                "Col=%s  KS=%.4f (p=%.4f)  Wasserstein=%.4f", col, ks_stat, ks_p, w_dist
            )
        return results

    def plot_ecdf(
        self,
        df_sample: pd.DataFrame,
        col: str,
        **kwargs,
    ) -> tuple[plt.Figure, plt.Axes]:
        """Plot ECDF comparison for a single column."""
        if not hasattr(self, "df_full_"):
            raise RuntimeError("Call fit() before plot_ecdf().")
        return plot_ecdf(self.df_full_, df_sample, col, **kwargs)
