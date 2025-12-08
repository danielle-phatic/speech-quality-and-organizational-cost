"""Model performance visualization functions.

Provides visualizations for model training, evaluation,
and prediction analysis.

Example:
    >>> from speech_quality.visualization.model import plot_prediction_scatter
    >>> fig = plot_prediction_scatter(y_true, y_pred)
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


def plot_prediction_scatter(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Predicted vs Actual MOS",
    figsize: tuple[int, int] = (8, 8),
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot scatter plot of predicted vs actual values with metrics.

    Args:
        y_true: True values
        y_pred: Predicted values
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure

    Returns:
        Matplotlib figure

    Example:
        >>> fig = plot_prediction_scatter(y_test, predictions)
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Scatter plot
    ax.scatter(y_true, y_pred, alpha=0.5, color="steelblue", edgecolor="white", s=50)

    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect")

    # Regression line
    slope, intercept, r_value, _, _ = stats.linregress(y_true, y_pred)
    line_x = np.array([min_val, max_val])
    line_y = slope * line_x + intercept
    ax.plot(line_x, line_y, "g-", linewidth=2, alpha=0.7, label="Regression")

    # Calculate metrics
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mae = np.mean(np.abs(y_true - y_pred))
    r2 = r_value**2

    # Add metrics text
    metrics_text = f"RMSE: {rmse:.3f}\nMAE: {mae:.3f}\nR²: {r2:.3f}\nPCC: {r_value:.3f}"
    ax.text(
        0.05,
        0.95,
        metrics_text,
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment="top",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
    )

    ax.set_xlabel("Actual MOS", fontsize=12)
    ax.set_ylabel("Predicted MOS", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    ax.set_aspect("equal")

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Residual Analysis",
    figsize: tuple[int, int] = (14, 5),
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot residual analysis: residuals vs predicted and histogram.

    Args:
        y_true: True values
        y_pred: Predicted values
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure

    Returns:
        Matplotlib figure

    Example:
        >>> fig = plot_residuals(y_test, predictions)
    """
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Residuals vs Predicted
    axes[0].scatter(y_pred, residuals, alpha=0.5, color="steelblue", edgecolor="white", s=50)
    axes[0].axhline(0, color="red", linestyle="--", linewidth=2)
    axes[0].set_xlabel("Predicted MOS", fontsize=12)
    axes[0].set_ylabel("Residual (Actual - Predicted)", fontsize=12)
    axes[0].set_title("Residuals vs Predicted", fontsize=12, fontweight="bold")

    # Residual histogram
    sns.histplot(residuals, kde=True, ax=axes[1], color="steelblue")
    axes[1].axvline(0, color="red", linestyle="--", linewidth=2)
    axes[1].axvline(
        residuals.mean(),
        color="green",
        linestyle="-",
        linewidth=2,
        label=f"Mean: {residuals.mean():.3f}",
    )
    axes[1].set_xlabel("Residual", fontsize=12)
    axes[1].set_ylabel("Count", fontsize=12)
    axes[1].set_title("Residual Distribution", fontsize=12, fontweight="bold")
    axes[1].legend()

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_learning_curves(
    train_scores: list[float],
    val_scores: list[float],
    metric_name: str = "RMSE",
    title: str = "Learning Curves",
    figsize: tuple[int, int] = (10, 6),
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot training and validation learning curves.

    Args:
        train_scores: Training scores per iteration/epoch
        val_scores: Validation scores per iteration/epoch
        metric_name: Name of the metric
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure

    Returns:
        Matplotlib figure

    Example:
        >>> fig = plot_learning_curves(train_rmse, val_rmse, "RMSE")
    """
    fig, ax = plt.subplots(figsize=figsize)

    iterations = range(1, len(train_scores) + 1)

    ax.plot(iterations, train_scores, "b-", linewidth=2, label="Training")
    ax.plot(iterations, val_scores, "r-", linewidth=2, label="Validation")

    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel(metric_name, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    # Mark best validation score
    best_idx = (
        np.argmin(val_scores)
        if "loss" in metric_name.lower()
        or "error" in metric_name.lower()
        or "rmse" in metric_name.lower()
        else np.argmax(val_scores)
    )
    ax.axvline(
        best_idx + 1, color="green", linestyle="--", alpha=0.7, label=f"Best: iter {best_idx + 1}"
    )

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_cv_results(
    cv_scores: np.ndarray,
    model_name: str = "Model",
    metric_name: str = "RMSE",
    figsize: tuple[int, int] = (10, 6),
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot cross-validation results with box plot and individual scores.

    Args:
        cv_scores: Array of cross-validation scores
        model_name: Name of the model
        metric_name: Name of the metric
        figsize: Figure size
        save_path: Path to save figure

    Returns:
        Matplotlib figure

    Example:
        >>> fig = plot_cv_results(cv_rmse_scores, "XGBoost", "RMSE")
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Box plot
    bp = ax.boxplot(cv_scores, patch_artist=True, widths=0.4)
    bp["boxes"][0].set_facecolor("steelblue")
    bp["boxes"][0].set_alpha(0.7)

    # Individual points
    x = np.ones(len(cv_scores)) + np.random.uniform(-0.1, 0.1, len(cv_scores))
    ax.scatter(x, cv_scores, color="coral", s=100, zorder=5, edgecolor="white")

    # Add mean line
    mean_score = np.mean(cv_scores)
    ax.axhline(
        mean_score, color="red", linestyle="--", linewidth=2, label=f"Mean: {mean_score:.4f}"
    )

    # Statistics text
    stats_text = f"Mean: {mean_score:.4f}\nStd: {np.std(cv_scores):.4f}\nMin: {np.min(cv_scores):.4f}\nMax: {np.max(cv_scores):.4f}"
    ax.text(
        1.3,
        np.mean(cv_scores),
        stats_text,
        fontsize=10,
        verticalalignment="center",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
    )

    ax.set_ylabel(metric_name, fontsize=12)
    ax.set_title(f"{model_name} Cross-Validation Results", fontsize=14, fontweight="bold")
    ax.set_xticks([1])
    ax.set_xticklabels([f"{len(cv_scores)}-Fold CV"])
    ax.legend(loc="upper right")

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_model_comparison(
    results: dict[str, dict[str, float]],
    metric: str = "rmse",
    title: str = "Model Comparison",
    figsize: tuple[int, int] = (10, 6),
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot comparison of multiple models.

    Args:
        results: Dictionary of {model_name: {metric: value}}
        metric: Metric to compare
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure

    Returns:
        Matplotlib figure

    Example:
        >>> results = {
        ...     "Linear": {"rmse": 0.45, "mae": 0.35},
        ...     "XGBoost": {"rmse": 0.32, "mae": 0.25}
        ... }
        >>> fig = plot_model_comparison(results, "rmse")
    """
    fig, ax = plt.subplots(figsize=figsize)

    models = list(results.keys())
    values = [results[m].get(metric, 0) for m in models]

    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(models)))
    bars = ax.bar(models, values, color=colors)

    # Add value labels
    for bar, val in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=11,
        )

    # Highlight best
    best_idx = (
        np.argmin(values)
        if "loss" in metric.lower()
        or "error" in metric.lower()
        or "rmse" in metric.lower()
        or "mae" in metric.lower()
        else np.argmax(values)
    )
    bars[best_idx].set_edgecolor("red")
    bars[best_idx].set_linewidth(3)

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel(metric.upper(), fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_error_by_mos_range(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    bins: list[float] | None = None,
    title: str = "Prediction Error by MOS Range",
    figsize: tuple[int, int] = (10, 6),
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot prediction error grouped by MOS score ranges.

    Args:
        y_true: True MOS values
        y_pred: Predicted MOS values
        bins: MOS score bin edges (defaults to [1, 2, 3, 4, 5])
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure

    Returns:
        Matplotlib figure

    Example:
        >>> fig = plot_error_by_mos_range(y_test, predictions)
    """
    if bins is None:
        bins = [1, 2, 3, 4, 5]
    fig, ax = plt.subplots(figsize=figsize)

    # Create DataFrame for analysis
    df = pd.DataFrame({"true": y_true, "pred": y_pred})
    df["error"] = df["true"] - df["pred"]
    df["abs_error"] = np.abs(df["error"])
    df["mos_range"] = pd.cut(
        df["true"], bins=bins, labels=[f"{bins[i]}-{bins[i + 1]}" for i in range(len(bins) - 1)]
    )

    # Box plot of errors by range
    sns.boxplot(data=df, x="mos_range", y="abs_error", ax=ax, palette="husl")

    ax.set_xlabel("MOS Score Range", fontsize=12)
    ax.set_ylabel("Absolute Error", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    # Add sample counts
    counts = df.groupby("mos_range").size()
    for i, (_label, count) in enumerate(counts.items()):
        ax.text(i, ax.get_ylim()[1] * 0.95, f"n={count}", ha="center", fontsize=10, color="gray")

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
