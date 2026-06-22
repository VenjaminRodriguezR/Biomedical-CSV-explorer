import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde

def get_plotly_palette(palette_name: str):
    """
    Return a Plotly color sequence based on a palette name.
    """

    palettes = {
        "Plotly": px.colors.qualitative.Plotly,
        "Viridis": px.colors.sequential.Viridis,
        "Cividis": px.colors.sequential.Cividis,
        "Plasma": px.colors.sequential.Plasma,
        "Inferno": px.colors.sequential.Inferno,
        "Turbo": px.colors.sequential.Turbo,
        "Set1": px.colors.qualitative.Set1,
        "Set2": px.colors.qualitative.Set2,
        "Pastel": px.colors.qualitative.Pastel,
        "Dark24": px.colors.qualitative.Dark24,
    }

    return palettes.get(palette_name, px.colors.qualitative.Plotly)

def apply_plotly_layout(
    fig,
    template: str = "plotly_white",
    width: int = 1000,
    height: int = 600
):
    """
    Apply shared layout settings to Plotly figures.
    """

    fig.update_layout(
        template=template,
        width=width,
        height=height,
        font=dict(size=13),
        margin=dict(l=40, r=40, t=70, b=40)
    )

    return fig
def plot_missingness(
    missing_df: pd.DataFrame,
    color_palette: str = "Plotly",
    template: str = "plotly_white",
    width: int = 1000,
    height: int = 600
):
    fig = px.bar(
        missing_df,
        x="column",
        y="missing_percent",
        title="Missing values by column",
        labels={
            "column": "Column",
            "missing_percent": "Missing values (%)"
        },
        color="missing_percent",
        color_continuous_scale=color_palette.lower()
        if color_palette in ["Viridis", "Cividis", "Plasma", "Inferno", "Turbo"]
        else "Viridis"
    )

    fig = apply_plotly_layout(fig, template, width, height)

    return fig


def detect_outliers_iqr(
    df: pd.DataFrame,
    column: str,
    iqr_multiplier: float = 1.5
) -> pd.Series:
    values = df[column].dropna()

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - iqr_multiplier * iqr
    upper_bound = q3 + iqr_multiplier * iqr

    return (df[column] < lower_bound) | (df[column] > upper_bound)


def plot_numeric_distribution(
    df: pd.DataFrame,
    column: str,
    outlier_mode: str = "keep",
    show_kde: bool = True,
    iqr_multiplier: float = 1.5,
    nbins: int = 40,
    color_palette: str = "Plotly",
    template: str = "plotly_white",
    width: int = 1000,
    height: int = 600
):
    """
    Plot numeric distribution with optional KDE and outlier handling.

    outlier_mode options:
    - "keep": include all values
    - "remove": remove outliers before plotting
    - "highlight": keep all values and mark outliers with star markers
    """

    plot_df = df[[column]].copy()
    plot_df = plot_df.dropna()

    if plot_df.empty:
        fig = go.Figure()
        fig.update_layout(title=f"No valid numeric data for {column}")
        return fig

    outlier_mask = detect_outliers_iqr(
        plot_df,
        column,
        iqr_multiplier=iqr_multiplier
    )

    plot_df["is_outlier"] = outlier_mask

    outliers_df = plot_df[plot_df["is_outlier"]].copy()

    if outlier_mode == "remove":
        plot_df = plot_df[~plot_df["is_outlier"]]

    fig = px.histogram(
        plot_df,
        x=column,
        nbins=nbins,
        histnorm="probability density",
        marginal="box",
        title=f"Distribution of {column}",
        labels={column: column},
        opacity=0.75,
        color_discrete_sequence=get_plotly_palette(color_palette)
    )

    if show_kde and len(plot_df[column].dropna()) > 1:
        values = plot_df[column].dropna().values

        if np.std(values) > 0:
            kde = gaussian_kde(values)
            x_range = np.linspace(values.min(), values.max(), 300)
            kde_values = kde(x_range)

            fig.add_trace(
                go.Scatter(
                    x=x_range,
                    y=kde_values,
                    mode="lines",
                    name="KDE",
                    line=dict(width=3)
                )
            )

    if outlier_mode == "highlight" and not outliers_df.empty:
        values = plot_df[column].dropna().values

        if len(values) > 0:
            y_marker = 0.02

            fig.add_trace(
                go.Scatter(
                    x=outliers_df[column],
                    y=[y_marker] * len(outliers_df),
                    mode="markers",
                    name="Outliers",
                    marker=dict(
                        symbol="star",
                        size=13,
                        line=dict(width=1)
                    ),
                    hovertemplate=(
                        f"{column}: " + "%{x}<br>"
                        "Type: Outlier<extra></extra>"
                    )
                )
            )

    fig.update_layout(
        xaxis_title=column,
        yaxis_title="Density",
        bargap=0.05
    )

    fig = apply_plotly_layout(fig, template, width, height)

    return fig


def plot_categorical_counts(
    df: pd.DataFrame,
    column: str,
    color_palette: str = "Plotly",
    template: str = "plotly_white",
    width: int = 1000,
    height: int = 600
):
    value_counts = df[column].value_counts(dropna=False).reset_index()
    value_counts.columns = [column, "count"]

    fig = px.bar(
        value_counts,
        x=column,
        y="count",
        title=f"Counts of {column}",
        labels={
            column: column,
            "count": "Count"
        },
        color=column,
        color_discrete_sequence=get_plotly_palette(color_palette)
    )

    fig = apply_plotly_layout(fig, template, width, height)

    return fig


def plot_correlation_heatmap(
    df_numeric: pd.DataFrame,
    cmap: str = "coolwarm",
    width: int = 10,
    height: int = 7
):
    corr = df_numeric.corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(width, height))

    sns.heatmap(
        corr,
        annot=False,
        cmap=cmap,
        center=0,
        ax=ax
    )

    ax.set_title("Correlation heatmap")

    return fig


def plot_group_boxplot(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
    color_palette: str = "Plotly",
    template: str = "plotly_white",
    width: int = 1000,
    height: int = 600
):
    fig = px.box(
        df,
        x=group_col,
        y=value_col,
        color=group_col,
        points="all",
        title=f"{value_col} by {group_col}",
        labels={
            group_col: group_col,
            value_col: value_col
        },
        color_discrete_sequence=get_plotly_palette(color_palette)
    )

    fig = apply_plotly_layout(fig, template, width, height)

    return fig

def plot_pca_scatter(
    pca_df: pd.DataFrame,
    explained_variance_df: pd.DataFrame,
    color_series: pd.Series | None = None,
    color_column: str | None = None,
    color_palette: str = "Plotly",
    template: str = "plotly_white",
    width: int = 1000,
    height: int = 600
):
    """
    Plot PC1 vs PC2 with optional coloring by a metadata column.
    """

    plot_df = pca_df.copy()

    if color_series is not None and color_column is not None:
        plot_df[color_column] = color_series.loc[pca_df.index]

        fig = px.scatter(
            plot_df,
            x="PC1",
            y="PC2",
            color=color_column,
            title="PCA: PC1 vs PC2",
            labels={
                "PC1": f"PC1 ({explained_variance_df.loc[0, 'explained_variance_percent']:.2f}%)",
                "PC2": f"PC2 ({explained_variance_df.loc[1, 'explained_variance_percent']:.2f}%)",
                color_column: color_column
            },
            hover_data=plot_df.columns,
            color_discrete_sequence=get_plotly_palette(color_palette)
        )
    else:
        fig = px.scatter(
            plot_df,
            x="PC1",
            y="PC2",
            title="PCA: PC1 vs PC2",
            labels={
                "PC1": f"PC1 ({explained_variance_df.loc[0, 'explained_variance_percent']:.2f}%)",
                "PC2": f"PC2 ({explained_variance_df.loc[1, 'explained_variance_percent']:.2f}%)"
            },
            hover_data=plot_df.columns,
            color_discrete_sequence=get_plotly_palette(color_palette)
        )

    fig.update_layout(
        xaxis_title=f"PC1 ({explained_variance_df.loc[0, 'explained_variance_percent']:.2f}%)",
        yaxis_title=f"PC2 ({explained_variance_df.loc[1, 'explained_variance_percent']:.2f}%)"
    )

    fig = apply_plotly_layout(fig, template, width, height)

    return fig

def plot_feature_importance(
    importance_df: pd.DataFrame,
    top_n: int = 15,
    color_palette: str = "Plotly",
    template: str = "plotly_white",
    width: int = 1000,
    height: int = 600
):
    plot_df = importance_df.head(top_n).copy()
    plot_df = plot_df.sort_values("importance", ascending=True)

    fig = px.bar(
        plot_df,
        x="importance",
        y="feature",
        orientation="h",
        title=f"Top {top_n} Random Forest feature importances",
        labels={
            "importance": "Feature importance",
            "feature": "Feature"
        },
        color="importance",
        color_continuous_scale=color_palette.lower()
        if color_palette in ["Viridis", "Cividis", "Plasma", "Inferno", "Turbo"]
        else "Viridis"
    )

    fig = apply_plotly_layout(fig, template, width, height)

    return fig

def plot_scatter_variables(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: str | None = None,
    color_palette: str = "Plotly",
    template: str = "plotly_white",
    width: int = 1000,
    height: int = 600
):
    """
    Scatter plot between two numeric variables, with optional coloring by another column.
    """

    plot_df = df.copy()

    if color_col is not None and color_col != "None":
        fig = px.scatter(
            plot_df,
            x=x_col,
            y=y_col,
            color=color_col,
            title=f"{y_col} vs {x_col}",
            labels={
                x_col: x_col,
                y_col: y_col,
                color_col: color_col
            },
            hover_data=plot_df.columns,
            color_discrete_sequence=get_plotly_palette(color_palette)
        )
    else:
        fig = px.scatter(
            plot_df,
            x=x_col,
            y=y_col,
            title=f"{y_col} vs {x_col}",
            labels={
                x_col: x_col,
                y_col: y_col
            },
            hover_data=plot_df.columns,
            color_discrete_sequence=get_plotly_palette(color_palette)
        )

    fig.update_traces(
        marker=dict(
            size=8,
            opacity=0.75,
            line=dict(width=0.5)
        )
    )

    fig.update_layout(
        xaxis_title=x_col,
        yaxis_title=y_col
    )

    fig = apply_plotly_layout(fig, template, width, height)

    return fig