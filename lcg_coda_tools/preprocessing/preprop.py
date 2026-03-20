"""
Preprocessing utilities for geochemical DataFrames.

Functions here are utility-style (stateless, standalone) rather than wrapped
in OOP classes, as they operate as independent data cleaning steps.
"""

import logging
import re

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def regex_pad_sample_name(srs: str) -> str:
    """
    Pad numeric sample name suffixes to the hundreds place.

    Parameters
    ----------
    srs : str

    Returns
    -------
    str
    """
    srs = re.sub(r"(?<=\()(?=\d{1}[\.|-])", "00", srs)
    srs = re.sub(r"(?<=\()(?=\d{2}[\.|-])", "0", srs)
    return srs


def id_unmarked_nd(
    df: pd.DataFrame,
    subset: list[str] | None = None,
    inplace: bool = False,
    lowerbound: float = 0.2,
    upperbound: float = 0.5,
    method: str = "neg",
    checkall: bool = False,
) -> dict:
    """
    Identify non-detects based on value-count frequency thresholds.

    A column value is flagged as a likely non-detect if it appears as the
    maximum or minimum of the column more than ``lowerbound`` fraction of
    the time, or if any single value appears more than ``upperbound`` of
    the time.

    Parameters
    ----------
    df : pd.DataFrame
    subset : list[str], optional
    inplace : bool, default False
        If True, convert flagged values using ``method``.
    lowerbound : float, default 0.2
        Frequency threshold for max/min values.
    upperbound : float, default 0.5
        Frequency threshold for any single value.
    method : str, default 'neg'
        Conversion when ``inplace=True``: ``'neg'`` → multiply by -1,
        ``'nan'`` → replace with NaN, ``'half'`` → replace with half value.
    checkall : bool, default False
        If True, also flag any value exceeding ``upperbound`` frequency.

    Returns
    -------
    dict
        ``{col: [flagged_values, ...]}``.
    """
    convertdict = {"neg": -1, "nan": np.nan, "half": 0.5}
    if subset is None:
        subset = df.columns.tolist()
    temp = df[subset].copy()
    nd_col: dict = {}

    for col in temp.select_dtypes(exclude="O"):
        vcount = temp[temp[col] >= 0][col].value_counts(normalize=True).sort_index()
        if len(vcount) == 0:
            continue
        if vcount.iloc[-1] > lowerbound:
            nd_col[col] = [vcount.index[-1]]
        if vcount.iloc[0] > lowerbound:
            nd_col[col] = nd_col.setdefault(col, []) + [vcount.index[0]]
        if vcount.max() > upperbound:
            nd_col[col] = nd_col.setdefault(col, []) + [vcount.idxmax()]
        if checkall:
            nd_col[col] = nd_col.setdefault(col, []) + [
                a for a in vcount.index if vcount[a] > upperbound
            ]

    for k, v in nd_col.items():
        nd_col[k] = list(set(v))

    if inplace:
        if method == "half":
            logger.warning(
                "id_unmarked_nd: 'half' method targets lowerbound values only — verify results."
            )
            for col, nd in nd_col.items():
                if len(nd) > 1:
                    nd_col[col] = [min(nd)]
                elif nd[0] == temp[col].min():
                    nd_col[col] = [nd[0]]
                elif nd[0] < temp[col].quantile(0.25):
                    nd_col[col] = [nd[0]]
                else:
                    nd_col[col] = []
            nd_col = {k: v for k, v in nd_col.items() if len(v) > 0}

        logger.info("id_unmarked_nd: converting to %s: %s", method, nd_col)
        for col, nd in nd_col.items():
            for n in nd:
                df[col] = df[col].replace(n, convertdict[method] * n)

    return nd_col


def drop_missing(
    df: pd.DataFrame,
    subset: list[str] | None = None,
    cutoff: float = 0.5,
    consider_ND: bool = False,
    ND_raw: bool = False,
    return_details: bool = True,
) -> pd.DataFrame | tuple[pd.DataFrame, list[str]]:
    """
    Drop columns exceeding a missing-value threshold.

    Parameters
    ----------
    df : pd.DataFrame
    subset : list[str], optional
    cutoff : float, default 0.5
        Fraction of non-missing values required to keep a column.
        Higher = more stringent retention.
    consider_ND : bool, default False
        Treat negative values as missing.
    ND_raw : bool, default False
        If True, parse ``<``/``>``-prefixed strings as negatives before
        checking. Requires ``consider_ND=True``.
    return_details : bool, default True
        If True, return a tuple ``(df_dropped, dropped_columns)``.

    Returns
    -------
    pd.DataFrame [, list[str]]
    """
    if subset is None:
        subset = df.columns.tolist()
    temp = df[subset].copy()

    if consider_ND:
        if ND_raw:
            for col in temp.select_dtypes("O"):
                temp[col] = temp[col].str.replace(r"<|>", "-", regex=True).apply(float)
        temp[temp < 0] = float("nan")

    temp.dropna(axis=1, thresh=int(cutoff * len(temp)), inplace=True)
    todrop = [c for c in subset if c not in temp.columns]

    result = df.drop(columns=todrop).copy()
    if return_details:
        return result, todrop
    return result


def check_double_metals(
    subset: list[str],
    df: pd.DataFrame,
    remove: str = "pct",
    keep: str = "ppm",
    splt: str = "_",
    drop: bool = True,
    remove_mostna: bool = True,
) -> list[str] | None:
    """
    Detect and optionally remove duplicate metal columns (e.g. both pct and ppm).

    Parameters
    ----------
    subset : list[str]
        Columns to scan.
    df : pd.DataFrame
    remove : str, default 'pct'
        Suffix type to remove when both are present.
    keep : str, default 'ppm'
    splt : str, default '_'
        Delimiter between element name and suffix.
    drop : bool, default True
        If True, drop the identified columns in-place on ``df``.
    remove_mostna : bool, default True
        If True, remove whichever of the two duplicates has more NaN values.

    Returns
    -------
    list[str] or None
        List of columns to remove (when ``drop=False``). Otherwise None.
    """
    strts = [
        a.split(splt)[0] for a in subset if a.split(splt)[1].lower() in [remove, keep]
    ]
    strts_dup = {a for a in strts if strts.count(a) > 1}

    if remove_mostna:
        to_rem: list[str] = []
        for s in strts_dup:
            to_rem.append(
                df[casematch([s + splt + remove, s + splt + keep], df.columns)]
                .isna()
                .sum()
                .idxmax()
            )
    else:
        to_rem = casematch([a.lower() + splt + remove for a in strts_dup], df.columns)

    if drop:
        df.drop(columns=to_rem, inplace=True)
        logger.info("check_double_metals: dropped %s", to_rem)
        return None
    return to_rem


def casematch(val: list[str] | str, cols: list[str]) -> list[str]:
    """
    Case-insensitive column name matching.

    Parameters
    ----------
    val : str or list[str]
        Names to look for.
    cols : list[str]
        Column pool.

    Returns
    -------
    list[str]
    """
    if isinstance(val, str):
        val = [val]
    return [a for a in cols for v in val if a.lower() == v.lower()]


def pct_to_ppm(
    df: pd.DataFrame,
    subset: list[str] | None = None,
    rename: bool = True,
    pct_tag: list[str] | None = None,
    new_tag: str = "ppm",
    warning_thresh: float = 50,
) -> None:
    """
    Convert percent columns to ppm (multiply by 10,000) in-place.

    Parameters
    ----------
    df : pd.DataFrame
        Modified in-place.
    subset : list[str], optional
    rename : bool, default True
        If True, rename columns replacing ``pct_tag`` with ``new_tag``.
    pct_tag : list[str], optional
        Substrings that indicate a percent column. Defaults to ``['pct']``.
    new_tag : str, default 'ppm'
    warning_thresh : float, default 50
        Warn if any value exceeds this threshold (likely already ppm).
    """
    if pct_tag is None:
        pct_tag = ["pct"]
    new_names: dict = {}
    cols = df[subset] if subset is not None else df

    for col in cols:
        for tag in pct_tag:
            if tag in col:
                if df[col].max() > warning_thresh:
                    logger.warning(
                        "pct_to_ppm: %s has values > %s — may already be in ppm.", col, warning_thresh
                    )
                df[col] = df[col] * 10_000
                new_names[col] = col.replace(tag, new_tag)

    if rename:
        df.rename(columns=new_names, inplace=True)


def isolate_metals_match_dfs(
    env_df: pd.DataFrame,
    exp_df: pd.DataFrame,
    env_st: str = "al_ppm",
    env_en: str = "zr_ppm",
    exp_st: str = "al_ppm",
    exp_en: str = "zr_ppm",
    dfs_isolated: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Extract shared metal columns between two DataFrames (environmental vs exploration).

    Matches on element prefix (case-insensitive, before the first ``_``).

    Parameters
    ----------
    env_df : pd.DataFrame
    exp_df : pd.DataFrame
    env_st : str, default 'al_ppm'
        First metals column in environmental DataFrame (positional slice).
    env_en : str, default 'zr_ppm'
    exp_st : str, default 'al_ppm'
    exp_en : str, default 'zr_ppm'
    dfs_isolated : bool, default False
        If True, treat both DataFrames as already limited to metals columns.

    Returns
    -------
    env_temp_met, exp_temp_met : pd.DataFrame
        Both sorted alphabetically and restricted to shared elements.
    """
    if not dfs_isolated:
        env_temp = env_df.loc[:, env_st:env_en].copy()
        exp_temp = exp_df.loc[:, exp_st:exp_en].copy()
    else:
        env_temp = env_df.copy()
        exp_temp = exp_df.copy()

    env_prefix = env_temp.columns.str.split("_").str[0].str.lower()
    exp_prefix = exp_temp.columns.str.split("_").str[0].str.lower()
    inboth = set(env_prefix) & set(exp_prefix)

    env_met_incl = [a for a in env_temp.columns if a.split("_")[0].lower() in inboth]
    exp_met_incl = [a for a in exp_temp.columns if a.split("_")[0].lower() in inboth]

    env_temp_met = env_temp[env_met_incl].reindex(sorted(env_temp[env_met_incl].columns), axis=1)
    exp_temp_met = exp_temp[exp_met_incl].reindex(sorted(exp_temp[exp_met_incl].columns), axis=1)
    return env_temp_met, exp_temp_met
