import numpy as np
import pandas as pd
import plotly.graph_objects as go


def annotate_loadings(
    ldg_df: pd.DataFrame,
    plotly_fig: go.Figure | None = None,
    x_col: str = "PC1",
    y_col: str = "PC2",
    column_for_labels: str = "metals",
) -> go.Figure:
    """
    Annotate loading vectors on a Plotly figure.

    Draws an arrow from the origin to each loading position and places a text
    label slightly beyond the arrow tip.

    Parameters
    ----------
    ldg_df : pd.DataFrame
        Loading matrix. Must contain ``x_col``, ``y_col``, and ``column_for_labels``.
    plotly_fig : go.Figure, optional
        Existing figure to annotate. A new figure is created if None.
    x_col : str, default 'PC1'
    y_col : str, default 'PC2'
    column_for_labels : str, default 'metals'

    Returns
    -------
    go.Figure
    """
    if plotly_fig is None:
        plotly_fig = go.Figure()

    for x, y, label in zip(ldg_df[x_col], ldg_df[y_col], ldg_df[column_for_labels]):
        plotly_fig.add_annotation(
            x=x,
            y=y,
            ax=0,
            ay=0,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.5,
            arrowwidth=0.8,
            arrowcolor="black",
        )
        norm = np.linalg.norm([x, y])
        direction = np.array([x, y]) / norm if norm > 0 else np.array([0.0, 0.0])
        offset = direction * 0.02
        plotly_fig.add_annotation(
            x=x + offset[0],
            y=y + offset[1],
            xref="x",
            yref="y",
            text=label,
            showarrow=False,
            font=dict(size=13, color="black"),
        )

    return plotly_fig
