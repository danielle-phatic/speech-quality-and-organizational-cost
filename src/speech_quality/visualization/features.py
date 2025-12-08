"""Feature visualization functions.

Provides visualizations for feature distributions, correlations,
and importance analysis.

Example:
    >>> from speech_quality.visualization.features import plot_feature_importance
    >>> fig = plot_feature_importance(model, feature_names)
    >>> fig.savefig("feature_importance.png")
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

# Set default style
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")


def plot_feature_distributions(
    df: pd.DataFrame,
    features: list[str],
    title: str = "Feature Distributions",
    ncols: int = 4,
    figsize: tuple[int, int] | None = None,
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot histogram distributions for multiple features.

    Args:
        df: DataFrame containing features
        features: List of feature column names
        title: Plot title
        ncols: Number of columns in subplot grid
        figsize: Figure size (width, height)
        save_path: Path to save figure

    Returns:
        Matplotlib figure

    Example:
        >>> fig = plot_feature_distributions(features_df, ['f0_mean', 'hnr_mean'])
    """
    available_features = [f for f in features if f in df.columns]
    if not available_features:
        raise ValueError(f"No features found in DataFrame: {features}")

    nrows = (len(available_features) + ncols - 1) // ncols
    if figsize is None:
        figsize = (4 * ncols, 3 * nrows)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.array(axes).flatten() if nrows > 1 or ncols > 1 else [axes]

    for i, feature in enumerate(available_features):
        ax = axes[i]
        data = df[feature].dropna()

        sns.histplot(data, kde=True, ax=ax, color="steelblue", alpha=0.7)
        ax.set_xlabel("")
        ax.set_title(feature.replace("_", " ").title(), fontsize=10)

        # Add mean line
        mean_val = data.mean()
        ax.axvline(mean_val, color="red", linestyle="--", alpha=0.7, label=f"μ={mean_val:.2f}")
        ax.legend(fontsize=8)

    # Hide empty subplots
    for j in range(len(available_features), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_correlation_matrix(
    df: pd.DataFrame,
    features: list[str],
    title: str = "Feature Correlation Matrix",
    figsize: tuple[int, int] = (14, 12),
    annot: bool = True,
    save_path: Path | None = None,
) -> tuple[plt.Figure, pd.DataFrame]:
    """Plot correlation heatmap for features.

    Args:
        df: DataFrame containing features
        features: List of feature column names
        title: Plot title
        figsize: Figure size
        annot: Whether to annotate cells with values
        save_path: Path to save figure

    Returns:
        Tuple of (figure, correlation matrix DataFrame)

    Example:
        >>> fig, corr_df = plot_correlation_matrix(df, feature_list)
    """
    available_features = [f for f in features if f in df.columns]
    if len(available_features) < 2:
        raise ValueError("Need at least 2 features for correlation matrix")

    corr_matrix = df[available_features].corr()

    # Create mask for upper triangle
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=annot,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
        annot_kws={"size": 8},
        cbar_kws={"shrink": 0.8},
    )

    ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig, corr_matrix


def plot_feature_importance(
    importance: np.ndarray,
    feature_names: list[str],
    title: str = "Feature Importance",
    top_n: int = 20,
    figsize: tuple[int, int] = (10, 8),
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot horizontal bar chart of feature importance.

    Args:
        importance: Array of importance scores
        feature_names: List of feature names
        title: Plot title
        top_n: Number of top features to show
        figsize: Figure size
        save_path: Path to save figure

    Returns:
        Matplotlib figure

    Example:
        >>> fig = plot_feature_importance(model.feature_importances_, features)
    """
    # Create DataFrame and sort
    importance_df = pd.DataFrame({"feature": feature_names, "importance": importance}).sort_values(
        "importance", ascending=True
    )

    # Take top N
    if len(importance_df) > top_n:
        importance_df = importance_df.tail(top_n)

    fig, ax = plt.subplots(figsize=figsize)

    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(importance_df)))
    bars = ax.barh(importance_df["feature"], importance_df["importance"], color=colors)

    ax.set_xlabel("Importance", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    # Add value labels
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 0.001,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.4f}",
            va="center",
            fontsize=9,
        )

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_feature_target_correlation(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    title: str = "Feature Correlations with Target",
    figsize: tuple[int, int] = (12, 8),
    save_path: Path | None = None,
) -> tuple[plt.Figure, pd.DataFrame]:
    """Plot feature correlations with target variable.

    Args:
        df: DataFrame with features and target
        features: List of feature column names
        target: Target column name
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure

    Returns:
        Tuple of (figure, correlations DataFrame)

    Example:
        >>> fig, corr_df = plot_feature_target_correlation(df, features, 'mos_score')
    """
    available_features = [f for f in features if f in df.columns]

    correlations = []
    for feature in available_features:
        data = df[[feature, target]].dropna()
        if len(data) > 10:
            r, p = stats.pearsonr(data[feature], data[target])
            correlations.append(
                {"feature": feature, "correlation": r, "p_value": p, "abs_correlation": abs(r)}
            )

    corr_df = pd.DataFrame(correlations)
    corr_df = corr_df.sort_values("abs_correlation", ascending=True)

    fig, ax = plt.subplots(figsize=figsize)

    colors = ["#e74c3c" if x < 0 else "#2ecc71" for x in corr_df["correlation"]]
    bars = ax.barh(corr_df["feature"], corr_df["correlation"], color=colors)

    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_xlabel(f"Pearson Correlation with {target}", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    # Add value labels
    for bar, val in zip(bars, corr_df["correlation"], strict=True):
        x_pos = val + 0.02 if val >= 0 else val - 0.02
        ha = "left" if val >= 0 else "right"
        ax.text(
            x_pos, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", ha=ha, fontsize=9
        )

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig, corr_df


def plot_boxplots_by_category(
    df: pd.DataFrame,
    features: list[str],
    category: str,
    title: str = "Feature Distributions by Category",
    ncols: int = 3,
    figsize: tuple[int, int] | None = None,
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot boxplots of features grouped by category.

    Args:
        df: DataFrame containing features and category
        features: List of feature column names
        category: Category column for grouping
        title: Plot title
        ncols: Number of columns in subplot grid
        figsize: Figure size
        save_path: Path to save figure

    Returns:
        Matplotlib figure

    Example:
        >>> fig = plot_boxplots_by_category(df, ['f0_mean'], 'degradation_type')
    """
    available_features = [f for f in features if f in df.columns]
    if not available_features or category not in df.columns:
        raise ValueError("Features or category not found in DataFrame")

    nrows = (len(available_features) + ncols - 1) // ncols
    if figsize is None:
        figsize = (5 * ncols, 4 * nrows)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.array(axes).flatten() if nrows > 1 or ncols > 1 else [axes]

    for i, feature in enumerate(available_features):
        ax = axes[i]
        sns.boxplot(data=df, x=category, y=feature, ax=ax, palette="husl")
        ax.set_xlabel("")
        ax.set_ylabel(feature.replace("_", " ").title(), fontsize=10)
        ax.tick_params(axis="x", rotation=45)

    for j in range(len(available_features), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def get_highly_correlated_features(
    corr_matrix: pd.DataFrame,
    threshold: float = 0.95,
) -> list[tuple[str, str, float]]:
    """Find pairs of highly correlated features.

    Args:
        corr_matrix: Correlation matrix DataFrame
        threshold: Correlation threshold (absolute value)

    Returns:
        List of (feature1, feature2, correlation) tuples

    Example:
        >>> pairs = get_highly_correlated_features(corr_df, threshold=0.9)
    """
    high_corr = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1, len(corr_matrix.columns)):
            if abs(corr_matrix.iloc[i, j]) > threshold:
                high_corr.append(
                    (corr_matrix.columns[i], corr_matrix.columns[j], corr_matrix.iloc[i, j])
                )

    return sorted(high_corr, key=lambda x: abs(x[2]), reverse=True)
