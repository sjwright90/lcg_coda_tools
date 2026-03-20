import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import pandas as pd
import seaborn as sns
from pandas import DataFrame
from sklearn.decomposition import PCA

from lcg_coda_tools.core.base import CodaBase


# ---------------------------------------------------------------------------
# Standalone plotting functions
# ---------------------------------------------------------------------------


def loadings_line_plot(
    ldg_mat: pd.DataFrame,
    pca1: str = "PC1",
    pca2: str = "PC2",
    alpha_lns: float = 0.8,
    labels: str = "metals",
    figsz: int = 10,
    t_sz: int = 11,
    color: str = "y",
    bold: bool = True,
    outlined: bool = True,
    ax: plt.Axes | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot loading vectors from origin for principal components.

    Parameters
    ----------
    ldg_mat : pd.DataFrame
        Loading matrix. Rows = variables; must contain ``pca1``, ``pca2``, and ``labels`` cols.
    pca1 : str, default 'PC1'
    pca2 : str, default 'PC2'
    alpha_lns : float, default 0.8
    labels : str, default 'metals'
        Column in ``ldg_mat`` with variable names.
    figsz : int, default 10
    t_sz : int, default 11
    color : str, default 'y'
    bold : bool, default True
    outlined : bool, default True
    ax : plt.Axes, optional

    Returns
    -------
    fig, ax
    """
    if pca1 not in ldg_mat.columns or pca2 not in ldg_mat.columns:
        raise ValueError(f"Columns {pca1!r} and {pca2!r} must be in ldg_mat.")

    if ax is None:
        fig, ax = plt.subplots(figsize=(figsz, figsz))
    else:
        fig = ax.get_figure()

    zros = np.zeros(len(ldg_mat))
    ax.plot([zros, ldg_mat[pca1]], [zros, ldg_mat[pca2]], color=color, alpha=alpha_lns)
    ax.axhline(0, color="k", linestyle="--", alpha=0.7)
    ax.axvline(0, color="k", linestyle="--", alpha=0.7)

    wgth = "bold" if bold else "normal"

    for loc, lab in zip(ldg_mat[[pca1, pca2]].values, ldg_mat[labels]):
        text = ax.annotate(
            lab,
            xy=loc * 1.1,
            size=t_sz,
            xytext=loc,
            textcoords="offset points",
            va="center",
            ha="center",
            weight=wgth,
        )
        if outlined:
            text.set_path_effects(
                [
                    path_effects.Stroke(linewidth=2, foreground="white"),
                    path_effects.Normal(),
                ]
            )
    return fig, ax


def pca_plot(
    plot_df: pd.DataFrame,
    ldg_mat: pd.DataFrame,
    exp_var: list[float] | np.ndarray,
    x: str,
    y: str,
    alpha: float | str = 1,
    **kwargs,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Biplot: scatter of PC scores overlaid with loading vectors.

    Parameters
    ----------
    plot_df : pd.DataFrame
        Must contain columns ``x`` and ``y`` (PC scores per sample).
    ldg_mat : pd.DataFrame
        Loading matrix with columns ``x`` and ``y`` and a ``labels`` column.
    exp_var : list[float]
        Explained variance ratios; index 0 for x-axis, 1 for y-axis.
    x : str
        Column name for x-axis (e.g. 'PC1').
    y : str
        Column name for y-axis (e.g. 'PC2').
    alpha : float or str, default 1
        Point alpha. If str, treated as a column in ``plot_df`` for per-point alpha.
    **kwargs
        Additional kwargs for ``seaborn.scatterplot`` and/or ``loadings_line_plot``.

    Returns
    -------
    fig, ax
    """
    _alpha = plot_df[alpha] if isinstance(alpha, str) else alpha

    if x not in ldg_mat.columns or y not in ldg_mat.columns:
        raise ValueError(f"{x!r} and {y!r} must be columns in ldg_mat.")
    if x not in plot_df.columns or y not in plot_df.columns:
        raise ValueError(f"{x!r} and {y!r} must be columns in plot_df.")

    _loading_kwargs_keys = [
        k for k in loadings_line_plot.__code__.co_varnames if k not in ("ldg_mat", "pca1", "pca2")
    ]
    _loading_kwargs = {k: v for k, v in kwargs.items() if k in _loading_kwargs_keys}
    kwargs = {k: v for k, v in kwargs.items() if k not in _loading_kwargs_keys}

    fig, ax = loadings_line_plot(ldg_mat, pca1=x, pca2=y, **_loading_kwargs)
    ax.set_xlabel(f"{x} ({exp_var[0]:.0%} variance)")
    ax.set_ylabel(f"{y} ({exp_var[1]:.0%} variance)")

    sns.scatterplot(data=plot_df, x=x, y=y, alpha=_alpha, ax=ax, **kwargs)

    _pc_x_l, _pc_x_u, _pc_y_l, _pc_y_u = axis_limits(plot_df[x], plot_df[y])
    _ldg_x_l, _ldg_x_u, _ldg_y_l, _ldg_y_u = axis_limits(ldg_mat[x], ldg_mat[y])
    _plot_lims = (
        min(_pc_x_l, _ldg_x_l),
        max(_pc_x_u, _ldg_x_u),
        min(_pc_y_l, _ldg_y_l),
        max(_pc_y_u, _ldg_y_u),
    )
    ax.set_xlim(_plot_lims[0] * 1.1, _plot_lims[1] * 1.1)
    ax.set_ylim(_plot_lims[2] * 1.1, _plot_lims[3] * 1.1)
    ax.grid(which="both", linestyle="--", linewidth=0.5, alpha=0.7)

    if ax.get_legend() is not None:
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    return fig, ax


def axis_limits(
    x: pd.Series | np.ndarray,
    y: pd.Series | np.ndarray,
) -> tuple[float, float, float, float]:
    """
    Square plot limits centred on the data midpoint.

    Parameters
    ----------
    x, y : array-like

    Returns
    -------
    xmin, xmax, ymin, ymax : float
    """
    xrange = float(np.abs(max(x) - min(x)))
    yrange = float(np.abs(max(y) - min(y)))
    xcenter = float(min(x)) + xrange / 2
    ycenter = float(min(y)) + yrange / 2
    diff = (max(xrange, yrange) / 2) * 1.05
    return xcenter - diff, xcenter + diff, ycenter - diff, ycenter + diff


def color_bars(
    axt: plt.Axes,
    len_mat: int | float | list,
    first_break_2: bool = False,
) -> plt.Axes:
    """
    Fill horizontal color bands on an axis (for factor loading plots).

    Parameters
    ----------
    axt : plt.Axes
    len_mat : numeric or list
        If numeric: terminal x position. If list: length determines terminal x.
    first_break_2 : bool, default False
        If True, color breaks start at ±0.2; otherwise at ±0.4.

    Returns
    -------
    plt.Axes
    """
    colors = ["skyblue", "green", "yellow", "orange"]
    x = np.arange(0, len_mat if isinstance(len_mat, (int, float)) else len(len_mat))
    ones = np.ones(len(x))

    if first_break_2:
        fill_mat = np.delete(np.arange(0.2, 1.21, 0.2), -2)
        for p in [1, -1]:
            for a, b, c in zip(p * fill_mat[:-1], p * fill_mat[1:], colors):
                axt.fill_between(x, ones * a, ones * b, facecolor=c, alpha=0.2)
    else:
        fill_mat = np.delete(np.arange(0.4, 1.41, 0.2), -3)
        for p in [1, -1]:
            for a, b, c in zip(p * fill_mat[:-1], p * fill_mat[1:], colors):
                axt.fill_between(x, ones * a, ones * b, facecolor=c, alpha=0.2)
    return axt


def factor_loading_plot(
    loading_matrix: pd.DataFrame,
    sort_on: str = "PC1",
    labels_col: str = "metals",
    first_break_2: bool = False,
    ttl: str = "Principal Component 1",
) -> plt.Figure:
    """
    Horizontal factor loading plot sorted by a given PC.

    Parameters
    ----------
    loading_matrix : pd.DataFrame
    sort_on : str, default 'PC1'
    labels_col : str, default 'metals'
    first_break_2 : bool, default False
    ttl : str, default 'Principal Component 1'

    Returns
    -------
    plt.Figure
    """
    loading_matrix.sort_values(by=sort_on, inplace=True, ascending=False)
    figx, axx = plt.subplots(1, figsize=(20, 8))
    loading_matrix.plot(
        x=labels_col, y=sort_on, marker=".", ms=10, color="k", ax=axx, linewidth=2, legend=False
    )
    axx.set_xticks(range(len(loading_matrix)))
    axx.set_xticklabels(loading_matrix[labels_col], fontsize=15)
    axx.set_xlabel("Variable", weight="medium", fontsize=25, labelpad=15)

    yticklabels = np.around(np.linspace(-2, 2, 21), decimals=1)
    axx.set_yticks(yticklabels)
    axx.set_yticklabels(yticklabels, fontsize=15)
    axx.set_ylabel("Factor Loading", weight="medium", fontsize=25, labelpad=15)

    axx = color_bars(axx, loading_matrix, first_break_2)
    axx.hlines(0, 0, len(loading_matrix) - 1, "k", linewidth=2, alpha=0.5)  # type: ignore[arg-type]
    axx.set_xlim(left=-1, right=len(loading_matrix) + 1)

    ylim = (
        max(np.abs([loading_matrix[sort_on].min(), loading_matrix[sort_on].max()])) * 1.1
    )
    axx.set_ylim(bottom=-ylim, top=ylim)
    axx.set_title(ttl, weight="medium", size=25, x=0.01, y=1.05, ha="left", va="center")
    axx.grid()
    return figx


def pca_explore(
    df: pd.DataFrame,
    prop_upto: float = 0.8,
    ttl: str = "Explained variance values and cumulative, up to 80%",
    return_pca_obj: bool = False,
) -> plt.Figure | tuple[plt.Figure, PCA]:
    """
    Apply PCA and plot explained variance (bar) + cumulative (line) up to ``prop_upto``.

    Parameters
    ----------
    df : pd.DataFrame
        Fully numeric DataFrame.
    prop_upto : float, default 0.8
    ttl : str
    return_pca_obj : bool, default False

    Returns
    -------
    fig [, pca]
    """
    temp_pca = PCA()
    temp_pca.fit(df)

    figx, axx = plt.subplots()
    exp_var = temp_pca.explained_variance_ratio_
    cumu_var = np.cumsum(exp_var)

    upto = cumu_var[cumu_var < prop_upto]
    exp_var_upto = exp_var[: len(upto)]

    axx.plot(upto)
    axx.bar(height=exp_var_upto, x=range(len(upto)))
    axx.set_title(ttl)
    axx.set_xlabel("PCA component")
    axx.set_ylabel("Proportion explained variance")

    if return_pca_obj:
        return figx, temp_pca
    return figx


def pca_loading_matrix(
    df: pd.DataFrame,
    labels_list: list[str] | None = None,
    exp_var_adj: bool = False,
    n_components: int = 6,
) -> tuple[PCA, np.ndarray, pd.DataFrame]:
    """
    Fit PCA and compute the loading matrix.

    Parameters
    ----------
    df : pd.DataFrame
        Fully numeric DataFrame.
    labels_list : list[str], optional
        Variable labels. Defaults to ``df.columns``.
    exp_var_adj : bool, default False
        Adjust loadings by sqrt(explained_variance).
    n_components : int, default 6

    Returns
    -------
    pca : sklearn PCA object
    scores : np.ndarray, shape (n_samples, n_components)
    ld_mat : pd.DataFrame
        Loading matrix with a ``'metals'`` column for labels.
    """
    if labels_list is None:
        labels_list = df.columns.tolist()
    # Guard against requesting more components than data allows
    n_components = min(n_components, df.shape[1], df.shape[0])
    temp_pca = PCA(n_components=n_components)
    df_pca = temp_pca.fit_transform(df)
    ld_mat = loading_matrix(temp_pca, labels_list, exp_var_adj)
    return temp_pca, df_pca, ld_mat


def loading_matrix(
    pca_obj: PCA,
    labels_list: list[str],
    exp_var_adj: bool = False,
) -> pd.DataFrame:
    """
    Build a loading matrix DataFrame from a fitted PCA object.

    Parameters
    ----------
    pca_obj : sklearn PCA
    labels_list : list[str]
        Variable names; length must match ``pca_obj.n_features_in_``.
    exp_var_adj : bool, default False
        If True, multiply loadings by sqrt(explained_variance).

    Returns
    -------
    pd.DataFrame
        Columns: PC1, PC2, … PCn, metals.
    """
    if exp_var_adj:
        mat = pca_obj.components_.T * np.sqrt(pca_obj.explained_variance_)
    else:
        mat = pca_obj.components_.T
    ld_mat = DataFrame(
        mat,
        columns=[f"PC{x + 1}" for x in range(pca_obj.components_.shape[0])],
        index=labels_list,
    )
    ld_mat["metals"] = labels_list
    return ld_mat


# ---------------------------------------------------------------------------
# OOP wrapper
# ---------------------------------------------------------------------------


class PCAVisualizer(CodaBase):
    """
    PCA fitting and biplot visualization.

    ``fit()`` runs PCA and stores scores, loadings, and explained variance.
    ``plot()`` produces a biplot using the stored fitted state.

    Parameters
    ----------
    n_components : int, default 6
        Number of PCA components. Capped at min(n_samples, n_features).
    exp_var_adj : bool, default False
        If True, adjust loadings by sqrt(explained_variance).
    """

    def __init__(self, n_components: int = 6, exp_var_adj: bool = False) -> None:
        self.n_components = n_components
        self.exp_var_adj = exp_var_adj

    def fit(
        self,
        df: pd.DataFrame,
        labels: list[str] | None = None,
        **kwargs,
    ) -> "PCAVisualizer":
        """
        Fit PCA on ``df`` and store scores, loadings, and explained variance.

        Parameters
        ----------
        df : pd.DataFrame
            Fully numeric. Must have no nulls.
        labels : list[str], optional
            Variable labels. Defaults to ``df.columns``.
        """
        self.validate_data(df)
        _labels = labels or df.columns.tolist()

        self.pca_, scores_arr, self.loadings_ = pca_loading_matrix(
            df, _labels, exp_var_adj=self.exp_var_adj, n_components=self.n_components
        )
        self.exp_var_: np.ndarray = self.pca_.explained_variance_ratio_
        n_comp_actual = scores_arr.shape[1]
        self.scores_ = DataFrame(
            scores_arr,
            columns=[f"PC{i + 1}" for i in range(n_comp_actual)],
            index=df.index,
        )
        self._log.debug(
            "PCAVisualizer fitted: %d components, %.1f%% variance explained.",
            n_comp_actual,
            float(self.exp_var_.sum()) * 100,
        )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Project ``df`` into the fitted PCA space."""
        if not hasattr(self, "pca_"):
            raise RuntimeError("Call fit() before transform().")
        arr = self.pca_.transform(df.values)
        return DataFrame(
            arr,
            columns=[f"PC{i + 1}" for i in range(arr.shape[1])],
            index=df.index,
        )

    def plot(
        self,
        x: str = "PC1",
        y: str = "PC2",
        **kwargs,
    ) -> tuple[plt.Figure, plt.Axes]:
        """
        Biplot using stored fitted scores and loadings.

        Parameters
        ----------
        x : str, default 'PC1'
        y : str, default 'PC2'
        **kwargs
            Passed to ``pca_plot`` (scatter and loading line kwargs).

        Returns
        -------
        fig, ax
        """
        if not hasattr(self, "scores_"):
            raise RuntimeError("Call fit() before plot().")
        return pca_plot(self.scores_, self.loadings_, self.exp_var_, x, y, **kwargs)

    def factor_loading_plot(
        self,
        sort_on: str = "PC1",
        **kwargs,
    ) -> plt.Figure:
        """Factor loading bar plot for a single PC."""
        if not hasattr(self, "loadings_"):
            raise RuntimeError("Call fit() before factor_loading_plot().")
        return factor_loading_plot(self.loadings_.copy(), sort_on=sort_on, **kwargs)

    def explore(self, **kwargs) -> plt.Figure:
        """Explained variance scree plot from the fitted PCA object."""
        if not hasattr(self, "pca_"):
            raise RuntimeError("Call fit() before explore().")
        exp_var = self.pca_.explained_variance_ratio_
        cumu_var = np.cumsum(exp_var)
        prop_upto = kwargs.pop("prop_upto", 0.8)

        figx, axx = plt.subplots()
        upto = cumu_var[cumu_var < prop_upto]
        exp_var_upto = exp_var[: len(upto)]
        axx.plot(upto)
        axx.bar(height=exp_var_upto, x=range(len(upto)))
        axx.set_xlabel("PCA component")
        axx.set_ylabel("Proportion explained variance")
        return figx
