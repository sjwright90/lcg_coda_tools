import logging

import numpy as np
import pandas as pd

from lcg_coda_tools.metrics.quality import SampleQuality
from lcg_coda_tools.sampling.samplers import KCenterSampler
from lcg_coda_tools.transforms.clr import CLRTransformer
from lcg_coda_tools.transforms.ilr import ILRTransformer
from lcg_coda_tools.visualization.pca_plots import PCAVisualizer

logger = logging.getLogger(__name__)


class CodaAnalysis:
    """
    Stateful master pipeline for compositional data analysis.

    Composes domain classes (CLRTransformer, ILRTransformer, KCenterSampler,
    SampleQuality, PCAVisualizer) behind a single, workflow-oriented interface.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset. A copy is stored on ``self.df_raw``.
    compositional_cols : list[str]
        Column names of the compositional block to analyse.

    Fitted state (trailing underscore convention)
    ---------------------------------------------
    df_transformed : pd.DataFrame or None
        Result of the most recent CLR or ILR transform.
    sampled_indices_ : np.ndarray or None
        Positional indices of the selected sample.
    ilr_basis_ : dict or None
        SBP dict from ILR fitting (populated by ``fit_ilr()``).

    Example
    -------
    >>> obj = CodaAnalysis(df, compositional_cols=["Al_ppm", "Fe_ppm", "Cu_ppm"])
    >>> obj.fit_clr()
    >>> obj.sample(n=50)
    >>> metrics = obj.evaluate()
    >>> fig, ax = obj.plot_pca()
    """

    def __init__(self, df: pd.DataFrame, compositional_cols: list[str]) -> None:
        self.df_raw: pd.DataFrame = df.copy()
        self.compositional_cols: list[str] = compositional_cols

        # Fitted state
        self.df_transformed: pd.DataFrame | None = None
        self.sampled_indices_: np.ndarray | None = None
        self.ilr_basis_: dict | None = None

        # Internal domain objects
        self._transformer: CLRTransformer | ILRTransformer | None = None
        self._sampler: KCenterSampler | None = None
        self._quality: SampleQuality | None = None
        self._visualizer: PCAVisualizer | None = None

    # ------------------------------------------------------------------
    # Transform
    # ------------------------------------------------------------------

    def fit_clr(self, scale: bool = True) -> "CodaAnalysis":
        """
        Apply CLR transformation to the compositional block.

        Parameters
        ----------
        scale : bool, default True
            Standardize after CLR (via StandardScaler).

        Returns
        -------
        self
        """
        t = CLRTransformer(scale=scale)
        subset = self.df_raw[self.compositional_cols]
        t.fit(subset)
        self.df_transformed = t.transform(subset)
        self._transformer = t
        logger.info("CodaAnalysis: CLR transform applied to %d columns.", len(self.compositional_cols))
        return self

    def fit_ilr(
        self,
        method: str = "hca",
        y: np.ndarray | None = None,
        **kwargs,
    ) -> "CodaAnalysis":
        """
        Fit ILR basis and transform the compositional block.

        The SBP is derived from:
        - ``method='hca'``: Ward-linkage hierarchical cluster analysis (unsupervised).
        - ``method='target'``: greedy supervised scoring against ``y``.

        Parameters
        ----------
        method : str, default 'hca'
        y : np.ndarray, optional
            Target variable; required when ``method='target'``.
        **kwargs
            Passed to :class:`~lcg_coda_tools.transforms.ilr.ILRTransformer`.

        Returns
        -------
        self

        Notes
        -----
        ``calculate_sbp_from_hca`` and ``calculate_sbp_from_target`` expect
        rows = parts, columns = samples. The compositional block is transposed
        internally before fitting, then transposed back after transform.
        """
        # ILR functions expect rows=parts, cols=samples — transpose for fitting
        subset_T = self.df_raw[self.compositional_cols].T

        t = ILRTransformer(method=method, **kwargs)
        t.fit(subset_T, y=y)
        self.ilr_basis_ = t.basis_

        # transform expects rows=samples, cols=parts — use standard orientation
        subset = self.df_raw[self.compositional_cols]
        self.df_transformed = t.transform(subset)
        self._transformer = t
        logger.info(
            "CodaAnalysis: ILR transform applied (method=%s), %d balances.",
            method,
            len(self.ilr_basis_),
        )
        return self

    def transform(self) -> pd.DataFrame:
        """
        Return the stored transformed DataFrame.

        Raises
        ------
        RuntimeError
            If ``fit_clr()`` or ``fit_ilr()`` has not been called.
        """
        if self.df_transformed is None:
            raise RuntimeError("Call fit_clr() or fit_ilr() first.")
        return self.df_transformed

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def sample(
        self,
        n: int,
        locked_indices: np.ndarray | None = None,
        kmeans_frac: float = 0.9,
        seed: int = 0,
        metric: str = "euclidean",
    ) -> np.ndarray:
        """
        Select ``n`` representative points from the transformed data.

        Uses a two-stage strategy: k-means medoids (``kmeans_frac`` of budget)
        followed by k-center greedy gap-fill.

        Parameters
        ----------
        n : int
        locked_indices : np.ndarray, optional
            Pre-selected (legacy) indices that must appear in the output.
        kmeans_frac : float, default 0.9
        seed : int, default 0
        metric : str, default 'euclidean'

        Returns
        -------
        np.ndarray
            Sorted positional indices. Also stored on ``self.sampled_indices_``.
        """
        if self.df_transformed is None:
            raise RuntimeError("Call fit_clr() or fit_ilr() before sample().")

        self._sampler = KCenterSampler(kmeans_frac=kmeans_frac, seed=seed, metric=metric)
        self._sampler.fit(self.df_transformed.values)
        self.sampled_indices_ = self._sampler.sample(n, locked_indices=locked_indices)
        logger.info("CodaAnalysis: selected %d points.", len(self.sampled_indices_))
        return self.sampled_indices_

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        cols: list[str] | None = None,
        log: bool = False,
        normalize: bool = False,
    ) -> dict[str, dict[str, float]]:
        """
        Compute KS and Wasserstein metrics for the current sample.

        Parameters
        ----------
        cols : list[str], optional
            Columns to evaluate. Defaults to ``self.compositional_cols``.
        log : bool, default False
        normalize : bool, default False

        Returns
        -------
        dict
            ``{col: {"ks_stat": float, "ks_p": float, "wasserstein": float}}``
        """
        if self.sampled_indices_ is None:
            raise RuntimeError("Call sample() before evaluate().")
        _cols = cols or self.compositional_cols
        df_sample = self.df_raw.iloc[self.sampled_indices_]

        self._quality = SampleQuality(log=log, normalize=normalize)
        self._quality.fit(self.df_raw)
        return self._quality.evaluate(df_sample, _cols)

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def plot_pca(
        self,
        x: str = "PC1",
        y: str = "PC2",
        n_components: int = 6,
        **kwargs,
    ):
        """
        Biplot of PCA scores from the transformed data.

        Parameters
        ----------
        x : str, default 'PC1'
        y : str, default 'PC2'
        n_components : int, default 6
        **kwargs
            Passed to :meth:`~lcg_coda_tools.visualization.pca_plots.PCAVisualizer.plot`.

        Returns
        -------
        fig, ax : matplotlib Figure and Axes.
        """
        if self.df_transformed is None:
            raise RuntimeError("Call fit_clr() or fit_ilr() before plot_pca().")

        self._visualizer = PCAVisualizer(n_components=n_components)
        self._visualizer.fit(self.df_transformed, labels=list(self.df_transformed.columns))
        return self._visualizer.plot(x=x, y=y, **kwargs)
