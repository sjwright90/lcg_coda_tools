import logging
from abc import ABC, abstractmethod

import pandas as pd


class CodaBase(ABC):
    """
    Abstract base class for all lcg_coda_tools domain estimators.

    Provides:
    - `_log` property: per-class logger (``logging.getLogger(ClassName)``).
    - `validate_data()`: checks for nulls and optional numeric-only constraint.
    - `fit_transform()`: convenience wrapper for ``fit(...).transform(...)``.

    Subclasses must implement `fit()` and `transform()`.
    """

    @property
    def _log(self) -> logging.Logger:
        return logging.getLogger(type(self).__name__)

    @abstractmethod
    def fit(self, df: pd.DataFrame, **kwargs) -> "CodaBase":
        """Fit the estimator to ``df``. Returns ``self`` for chaining."""
        ...

    @abstractmethod
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted transformation. Returns a DataFrame."""
        ...

    def validate_data(self, df: pd.DataFrame, require_numeric: bool = True) -> None:
        """
        Validate input DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
        require_numeric : bool, default True
            If True, raise if any non-numeric columns are present.

        Raises
        ------
        ValueError
            If null values or non-numeric columns are found.
        """
        if df.isnull().values.any():
            raise ValueError(
                f"{type(self).__name__}: input DataFrame contains null/NaN values."
            )
        if require_numeric:
            non_numeric = df.select_dtypes(exclude="number").columns.tolist()
            if non_numeric:
                raise ValueError(
                    f"{type(self).__name__}: non-numeric columns found: {non_numeric}"
                )

    def fit_transform(self, df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """Fit and immediately transform. Equivalent to ``fit(df, **kwargs).transform(df)``."""
        return self.fit(df, **kwargs).transform(df)
