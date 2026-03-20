import numpy as np
import pandas as pd


def df_anynull(df: pd.DataFrame) -> bool:
    """
    Test if any NaN/null cells exist in a pandas DataFrame.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    bool
        True if null present, False otherwise.
    """
    return df.isnull().values.any()


def get_max_max(x, y) -> float:
    """
    Return the absolute maximum value across two array-likes.

    Parameters
    ----------
    x : array-like, numeric
    y : array-like, numeric

    Returns
    -------
    float
    """
    return max(max(np.abs(x)), max(np.abs(y)))
