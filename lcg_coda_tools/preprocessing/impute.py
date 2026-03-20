import logging

import numpy as np
import pandas as pd
from pandas import DataFrame
from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler

from lcg_coda_tools.core.base import CodaBase

logger = logging.getLogger(__name__)


def impute_df(
    df: pd.DataFrame,
    subset: list[str] | None = None,
    scale: bool = False,
    neigh: int = 5,
) -> pd.DataFrame:
    """
    Two-pass KNN imputation for compositional data with non-detect handling.

    Pass 1: impute the full subset (treat all values as potentially missing).
    Pass 2: mask originally non-positive values as NaN (treating them as
    non-detects), then re-impute using the pass-1 result as a reference.

    Parameters
    ----------
    df : pd.DataFrame
        Numeric DataFrame of chemical values.
    subset : list[str], optional
        Columns to impute. Defaults to all columns.
    scale : bool, default False
        If True, MinMax-scale before imputation and inverse-transform after.
    neigh : int, default 5
        Number of neighbors for KNNImputer.

    Returns
    -------
    pd.DataFrame
        Imputed values for the subset columns.
    """
    imputer_0 = KNNImputer(n_neighbors=neigh)
    imputer_1 = KNNImputer(n_neighbors=neigh)
    if subset is None:
        subset = df.columns.tolist()

    temp = np.abs(df[subset].copy().reset_index(drop=True))

    if scale:
        scaler = MinMaxScaler()
        temp = DataFrame(scaler.fit_transform(temp), columns=temp.columns)

    temp_knn = DataFrame(imputer_0.fit_transform(temp), columns=temp.columns)

    if not temp_knn.index.equals(temp.index):
        temp.index = temp_knn.index

    temp.update(temp_knn)

    temp_ND_replace = df[subset].copy().reset_index(drop=True)
    temp_ND_NaN = temp_ND_replace.mask(temp_ND_replace > 0, np.nan)

    if not temp_ND_replace.index.equals(temp_ND_NaN.index):
        temp_ND_NaN.index = temp_ND_replace.index

    temp_ND_NaN.fillna(temp, inplace=True)

    assert temp_ND_NaN.isna().sum().sum() == 0

    temp_ND_NaN.mask(temp_ND_NaN < 0, np.nan, inplace=True)

    # If no non-positives were present the second mask produces no NaNs — that's fine
    n_nd = temp_ND_NaN.isna().sum().sum()
    if n_nd == 0:
        logger.info("impute_df: no negative/zero values found in subset; second pass skipped.")
    else:
        temp_ND_NaN_imputed = DataFrame(
            imputer_1.fit_transform(temp_ND_NaN), columns=temp_ND_NaN.columns
        )
        if not temp_ND_NaN_imputed.index.equals(temp_ND_NaN.index):
            temp_ND_NaN_imputed.index = temp_ND_NaN.index

        if scale:
            temp_ND_NaN_imputed = DataFrame(
                scaler.inverse_transform(temp_ND_NaN_imputed),
                columns=temp_ND_NaN_imputed.columns,
                index=temp_ND_NaN_imputed.index,
            )
        temp_ND_NaN.update(temp_ND_NaN_imputed)

    return temp_ND_NaN


class DataImputer(CodaBase):
    """
    KNN-based imputation for compositional data with non-detect handling.

    Wraps :func:`impute_df`. Stateless — no pre-fitting needed.

    Parameters
    ----------
    subset : list[str], optional
        Columns to impute. Defaults to all columns.
    scale : bool, default False
        MinMax-scale before/after imputation.
    n_neighbors : int, default 5
    """

    def __init__(
        self,
        subset: list[str] | None = None,
        scale: bool = False,
        n_neighbors: int = 5,
    ) -> None:
        self.subset = subset
        self.scale = scale
        self.n_neighbors = n_neighbors

    def fit(self, df: pd.DataFrame, **kwargs) -> "DataImputer":
        """No-op — imputer is stateless."""
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply two-pass KNN imputation."""
        return impute_df(df, subset=self.subset, scale=self.scale, neigh=self.n_neighbors)
