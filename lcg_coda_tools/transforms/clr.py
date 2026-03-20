import numpy as np
import pandas as pd
from pandas import DataFrame
from sklearn.preprocessing import StandardScaler

from lcg_coda_tools.core.base import CodaBase
from lcg_coda_tools.core.utils import df_anynull


def _clr(X: np.ndarray) -> np.ndarray:
    """
    Centred Log-Ratio (CLR) transformation.

    Steps: closure (divide by row sum) → log → subtract row-wise geometric mean.

    Parameters
    ----------
    X : np.ndarray, shape (N, D)
        Strictly positive compositional data. All zeros or negatives will
        produce -inf in the log step.

    Returns
    -------
    np.ndarray, shape (N, D)
        CLR-transformed array.
    """
    X = np.array(X)
    X = np.divide(X, np.sum(X, axis=1).reshape(-1, 1))  # closure
    Y = np.log(X)
    nvars = max(X.shape[1], 1)
    G = (1 / nvars) * np.nansum(Y, axis=1)[:, np.newaxis]  # row geometric mean in log space
    Y -= G
    return Y


def _clr_trans_scale(
    df: pd.DataFrame,
    subset_start: str | None = None,
    subset_end: str | None = None,
    scale: bool = True,
) -> DataFrame | tuple[DataFrame, DataFrame]:
    """
    Apply CLR transformation and optionally StandardScaler to a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
    subset_start : str, optional
        First column of the compositional subset (inclusive, positional slice).
    subset_end : str, optional
        Last column of the compositional subset (inclusive, positional slice).
        Ignored if ``subset_start`` is None.
    scale : bool, default True
        Whether to apply StandardScaler after CLR.

    Returns
    -------
    DataFrame
        CLR (and optionally scaled) values for the subset columns.
        If ``subset_start`` is specified, also returns a second DataFrame that
        is a copy of ``df`` with the treated columns replaced.

    Raises
    ------
    ValueError
        If the input contains null values.
    """
    temp_idx = df.index.copy()

    if subset_start is not None:
        if subset_end is not None:
            temp = df.loc[:, subset_start:subset_end].copy().reset_index(drop=True)
        else:
            temp = df.loc[:, subset_start:].copy().reset_index(drop=True)
    else:
        temp = df.copy().reset_index(drop=True)

    if df_anynull(temp):
        raise ValueError("Null values in DataFrame — CLR requires no missing data.")

    temp_clr = _clr(temp.values)

    if scale:
        try:
            temp_sc = DataFrame(
                StandardScaler().fit_transform(temp_clr),
                columns=temp.columns,
                index=temp.index,
            )
        except Exception:
            raise ValueError(
                "Zeros in the DataFrame cause CLR to produce -inf, breaking StandardScaler. "
                "Remove or impute zeros before transforming."
            )
    else:
        temp_sc = DataFrame(temp_clr, columns=temp.columns, index=temp_idx)

    if subset_start is not None:
        assert df.index.equals(temp_sc.index), (
            "Index of original DataFrame and CLR DataFrame do not match."
        )
        temp_full = df.drop(columns=temp_sc.columns).copy().join(temp_sc)
        return temp_sc, temp_full
    return temp_sc


class CLRTransformer(CodaBase):
    """
    Centred Log-Ratio (CLR) transformer for compositional data.

    Wraps the CLR transformation with optional StandardScaler. Stateless
    (configuration is fixed at init); ``fit()`` records column names only.

    Parameters
    ----------
    subset_start : str, optional
        First column of the compositional block (positional slice).
    subset_end : str, optional
        Last column of the compositional block. Ignored if ``subset_start`` is None.
    scale : bool, default True
        Whether to apply StandardScaler after CLR.
    """

    def __init__(
        self,
        subset_start: str | None = None,
        subset_end: str | None = None,
        scale: bool = True,
    ) -> None:
        self.subset_start = subset_start
        self.subset_end = subset_end
        self.scale = scale
        self._is_fitted: bool = False

    def fit(self, df: pd.DataFrame, **kwargs) -> "CLRTransformer":
        """Record column names. CLR has no fitted parameters."""
        self.feature_names_in_ = self._resolve_columns(df)
        self._is_fitted = True
        self._log.debug("CLRTransformer fitted on %d columns.", len(self.feature_names_in_))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply CLR (and optional scaling) to ``df``.

        Returns
        -------
        pd.DataFrame
            CLR-transformed subset columns only.
        """
        if not self._is_fitted:
            raise RuntimeError("Call fit() before transform().")
        result = _clr_trans_scale(df, self.subset_start, self.subset_end, self.scale)
        if isinstance(result, tuple):
            return result[0]
        return result

    def _resolve_columns(self, df: pd.DataFrame) -> list[str]:
        if self.subset_start is not None:
            if self.subset_end is not None:
                return df.loc[:, self.subset_start : self.subset_end].columns.tolist()
            return df.loc[:, self.subset_start :].columns.tolist()
        return df.columns.tolist()


def pc_scaler(series: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """
    Min-max scaler normalised by range.

    Parameters
    ----------
    series : pd.Series or pd.DataFrame

    Returns
    -------
    Same type as input, divided by (max - min).
    """
    return series / (series.max() - series.min())


def make_df_for_biplot(
    trnf_data: np.ndarray,
    full_df: pd.DataFrame,
    col_list: list[str] | None = None,
    num_comp: int = 2,
    scale: bool = True,
    prefix: str = "PC",
) -> pd.DataFrame:
    """
    Extract PCs and selected metadata columns for bi-plots.

    Parameters
    ----------
    trnf_data : np.ndarray, shape (n_samples, n_dims)
        Output of a dimensionality reduction algorithm.
    full_df : pd.DataFrame
        Full dataset; non-numeric columns are pulled from here.
    col_list : list[str]
        Columns to extract from ``full_df``. Pass ``[]`` to extract nothing.
    num_comp : int, default 2
        Number of components to extract. Must be <= ``trnf_data.shape[1]``.
    scale : bool, default True
        Whether to apply range-normalisation (via ``pc_scaler``) to PC columns.
    prefix : str, default 'PC'
        Prefix for component column names.

    Returns
    -------
    pd.DataFrame
    """
    if col_list is None:
        raise ValueError("col_list must be provided; pass [] to extract no metadata.")

    colnames = [f"{prefix}{x + 1}" for x in range(num_comp)]
    temp = DataFrame(
        trnf_data[:, :num_comp], columns=colnames, index=full_df.index
    ).join(full_df[col_list])
    temp.columns = colnames + col_list

    if scale:
        temp[colnames] = pc_scaler(temp[colnames])

    return temp


def npr_to_bins(
    nprseries: pd.Series,
    bins: list[float] | None = None,
    min_size: int = 15,
    max_size: int = 300,
    reverse: bool = False,
    label: str = "NPR",
) -> tuple[pd.Categorical, pd.Series]:
    """
    Convert NPR (or similar ratio) values to categorical bins with associated sizes.

    Parameters
    ----------
    nprseries : pd.Series
    bins : list[float], optional
        Interior bin edges. Defaults to ``[0.2, 3]``.
        ``-inf`` and ``inf`` are prepended/appended automatically.
    min_size : int, default 15
        Minimum marker size for the lowest bin.
    max_size : int, default 300
        Maximum marker size for the highest bin.
    reverse : bool, default False
        If True, reverse the size gradient.
    label : str, default 'NPR'

    Returns
    -------
    splits_cat : pd.Categorical
    splits_size : pd.Series of int
    """
    from pandas import cut

    if bins is None:
        bins = [0.2, 3]
    bins = [-np.inf] + bins + [np.inf]
    lb_start = [f"{label}<{bins[1]}"]
    lb_end = [f"{label}>{bins[-2]}"]
    lb_mid = [f"{bins[x]}<{label}<{bins[x + 1]}" for x in range(1, len(bins) - 2)]
    splits_cat = cut(nprseries, bins=bins, labels=lb_start + lb_mid + lb_end)
    sizes = np.linspace(min_size, max_size, len(bins) - 1).astype(int)
    if reverse:
        sizes = sizes[::-1]
    splits_size = splits_cat.map(  # type: ignore[union-attr]
        dict(zip(splits_cat.cat.categories, sizes))
    ).astype(int)
    return splits_cat, splits_size
