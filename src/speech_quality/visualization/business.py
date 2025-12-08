"""Business metrics visualization functions.

Provides visualizations for business impact metrics,
cost analysis, and organizational insights.

Example:
    >>> from speech_quality.visualization.business import plot_mos_business_impact
    >>> fig = plot_mos_business_impact()
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Set default style
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")


def plot_mos_business_impact(
    mos_range: np.ndarray = None,
    title: str = "MOS Score Business Impact",
    figsize: tuple[int, int] = (14, 10),
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot MOS score impact on business metrics.

    Shows how MOS scores affect various business metrics including
    clarity index, meeting effectiveness, and annual costs.

    Args:
        mos_range: Array of MOS values to plot (default 1-5)
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure

    Returns:
        Matplotlib figure

    Example:
        >>> fig = plot_mos_business_impact()
    """
    if mos_range is None:
        mos_range = np.linspace(1, 5, 100)

    # Calculate business metrics for each MOS
    # Using simplified formulas from BusinessMetricsCalculator
    cci = ((mos_range - 1.0) / 4.0) * 100.0
    cci = np.where(mos_range < 3.0, np.maximum(0, cci - (3.0 - mos_range) * 10), cci)

    # Meeting effectiveness approximation
    meeting_eff = np.interp(mos_range, [1, 2, 3, 4, 5], [40, 55, 70, 85, 95])

    # Annual cost per employee (simplified)
    hourly_rate = 65.0
    meeting_hours_per_week = 12.0
    working_weeks = 48
    productivity_loss = 1 - (meeting_eff / 100)
    annual_cost = productivity_loss * hourly_rate * meeting_hours_per_week * 0.7 * working_weeks

    # Misunderstanding probability
    misunderstanding = np.interp(
        mos_range, [1, 2, 2.5, 3, 3.5, 4, 4.5, 5], [0.80, 0.60, 0.45, 0.30, 0.20, 0.10, 0.05, 0.02]
    )

    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # Communication Clarity Index
    axes[0, 0].plot(mos_range, cci, "b-", linewidth=2.5)
    axes[0, 0].fill_between(mos_range, 0, cci, alpha=0.3)
    axes[0, 0].axhline(70, color="green", linestyle="--", alpha=0.7, label="Good threshold")
    axes[0, 0].axhline(50, color="orange", linestyle="--", alpha=0.7, label="Fair threshold")
    axes[0, 0].set_xlabel("MOS Score", fontsize=12)
    axes[0, 0].set_ylabel("Communication Clarity Index", fontsize=12)
    axes[0, 0].set_title("Communication Clarity Index (0-100)", fontsize=12, fontweight="bold")
    axes[0, 0].set_xlim(1, 5)
    axes[0, 0].set_ylim(0, 100)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Meeting Effectiveness
    axes[0, 1].plot(mos_range, meeting_eff, "g-", linewidth=2.5)
    axes[0, 1].fill_between(mos_range, 0, meeting_eff, alpha=0.3, color="green")
    axes[0, 1].set_xlabel("MOS Score", fontsize=12)
    axes[0, 1].set_ylabel("Effective Meeting Time (%)", fontsize=12)
    axes[0, 1].set_title("Meeting Effectiveness", fontsize=12, fontweight="bold")
    axes[0, 1].set_xlim(1, 5)
    axes[0, 1].set_ylim(0, 100)
    axes[0, 1].grid(True, alpha=0.3)

    # Annual Cost
    axes[1, 0].plot(mos_range, annual_cost, "r-", linewidth=2.5)
    axes[1, 0].fill_between(mos_range, 0, annual_cost, alpha=0.3, color="red")
    axes[1, 0].set_xlabel("MOS Score", fontsize=12)
    axes[1, 0].set_ylabel("Annual Cost per Employee ($)", fontsize=12)
    axes[1, 0].set_title("Productivity Loss Cost", fontsize=12, fontweight="bold")
    axes[1, 0].set_xlim(1, 5)
    axes[1, 0].grid(True, alpha=0.3)

    # Cost savings annotation
    cost_at_3 = np.interp(3, mos_range, annual_cost)
    cost_at_4 = np.interp(4, mos_range, annual_cost)
    savings = cost_at_3 - cost_at_4
    axes[1, 0].annotate(
        f"Improving MOS 3→4\nsaves ${savings:,.0f}/yr",
        xy=(3.5, (cost_at_3 + cost_at_4) / 2),
        fontsize=10,
        ha="center",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
    )

    # Misunderstanding Probability
    axes[1, 1].plot(mos_range, misunderstanding * 100, "purple", linewidth=2.5)
    axes[1, 1].fill_between(mos_range, 0, misunderstanding * 100, alpha=0.3, color="purple")
    axes[1, 1].set_xlabel("MOS Score", fontsize=12)
    axes[1, 1].set_ylabel("Misunderstanding Probability (%)", fontsize=12)
    axes[1, 1].set_title("Risk of Miscommunication", fontsize=12, fontweight="bold")
    axes[1, 1].set_xlim(1, 5)
    axes[1, 1].set_ylim(0, 100)
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_cost_breakdown(
    mos_score: float = 3.0,
    hourly_rate: float = 65.0,
    meeting_hours_per_week: float = 12.0,
    num_employees: int = 100,
    title: str = "Annual Cost Impact Breakdown",
    figsize: tuple[int, int] = (12, 6),
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot breakdown of costs due to poor audio quality.

    Args:
        mos_score: Current MOS score
        hourly_rate: Average employee hourly rate
        meeting_hours_per_week: Weekly meeting hours
        num_employees: Number of employees
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure

    Returns:
        Matplotlib figure

    Example:
        >>> fig = plot_cost_breakdown(mos_score=3.0, num_employees=500)
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Calculate costs
    meeting_eff = np.interp(mos_score, [1, 2, 3, 4, 5], [40, 55, 70, 85, 95]) / 100
    productivity_loss = 1 - meeting_eff

    working_weeks = 48
    remote_pct = 0.70

    lost_meeting_time = productivity_loss * meeting_hours_per_week * remote_pct
    annual_lost_hours = lost_meeting_time * working_weeks

    direct_cost = annual_lost_hours * hourly_rate
    rework_cost = direct_cost * 0.3  # 30% rework overhead
    clarification_cost = direct_cost * 0.15  # 15% clarification time

    total_per_employee = direct_cost + rework_cost + clarification_cost
    _ = total_per_employee * num_employees  # noqa: F841

    # Pie chart - cost breakdown
    costs = [direct_cost, rework_cost, clarification_cost]
    labels = ["Lost Productivity", "Rework Costs", "Clarification Time"]
    colors = ["#e74c3c", "#f39c12", "#9b59b6"]

    axes[0].pie(
        costs, labels=labels, autopct="%1.1f%%", colors=colors, explode=(0.05, 0, 0), startangle=90
    )
    axes[0].set_title(f"Cost Distribution at MOS {mos_score}", fontsize=12, fontweight="bold")

    # Bar chart - comparison by MOS
    mos_levels = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5]
    total_costs = []
    for mos in mos_levels:
        eff = np.interp(mos, [1, 2, 3, 4, 5], [40, 55, 70, 85, 95]) / 100
        loss = 1 - eff
        cost = loss * meeting_hours_per_week * remote_pct * working_weeks * hourly_rate * 1.45
        total_costs.append(cost * num_employees)

    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(mos_levels)))
    bars = axes[1].bar([str(m) for m in mos_levels], np.array(total_costs) / 1e6, color=colors)

    axes[1].set_xlabel("MOS Score", fontsize=12)
    axes[1].set_ylabel("Annual Organizational Cost ($M)", fontsize=12)
    axes[1].set_title(
        f"Total Cost by MOS Level ({num_employees} employees)", fontsize=12, fontweight="bold"
    )

    # Add value labels
    for bar, cost in zip(bars, total_costs, strict=True):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.05,
            f"${cost / 1e6:.2f}M",
            ha="center",
            fontsize=10,
        )

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_roi_improvement(
    current_mos: float = 3.0,
    target_mos: float = 4.0,
    num_employees: int = 100,
    hourly_rate: float = 65.0,
    title: str = "ROI of Quality Improvement",
    figsize: tuple[int, int] = (10, 6),
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot return on investment for improving audio quality.

    Args:
        current_mos: Current MOS score
        target_mos: Target MOS score
        num_employees: Number of employees
        hourly_rate: Average hourly rate
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure

    Returns:
        Matplotlib figure

    Example:
        >>> fig = plot_roi_improvement(current_mos=3.0, target_mos=4.2)
    """
    fig, ax = plt.subplots(figsize=figsize)

    def calc_annual_cost(mos):
        eff = np.interp(mos, [1, 2, 3, 4, 5], [40, 55, 70, 85, 95]) / 100
        loss = 1 - eff
        return loss * 12 * 0.7 * 48 * hourly_rate * 1.45 * num_employees

    current_cost = calc_annual_cost(current_mos)
    target_cost = calc_annual_cost(target_mos)
    savings = current_cost - target_cost

    # Bar comparison
    categories = [f"Current\n(MOS {current_mos})", f"Target\n(MOS {target_mos})", "Annual\nSavings"]
    values = [current_cost / 1e6, target_cost / 1e6, savings / 1e6]
    colors = ["#e74c3c", "#2ecc71", "#3498db"]

    bars = ax.bar(categories, values, color=colors, edgecolor="white", linewidth=2)

    # Add value labels
    for bar, val in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.05,
            f"${val:.2f}M",
            ha="center",
            fontsize=12,
            fontweight="bold",
        )

    # Add improvement arrow
    ax.annotate(
        "",
        xy=(1, values[1] + 0.1),
        xytext=(0, values[0] + 0.1),
        arrowprops={"arrowstyle": "->", "color": "green", "lw": 2},
    )

    ax.set_ylabel("Annual Cost ($M)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylim(0, max(values) * 1.3)

    # Summary text
    summary = f"Improving MOS from {current_mos} to {target_mos}\n"
    summary += f"saves ${savings:,.0f} annually\n"
    summary += f"({savings / current_cost * 100:.1f}% reduction)"
    ax.text(
        2.5,
        max(values) * 0.7,
        summary,
        fontsize=11,
        ha="center",
        bbox={"boxstyle": "round", "facecolor": "lightyellow", "alpha": 0.8},
    )

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_quality_dashboard(
    metrics: dict[str, float],
    mos_score: float,
    title: str = "Audio Quality Dashboard",
    figsize: tuple[int, int] = (14, 8),
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot comprehensive quality dashboard with key metrics.

    Args:
        metrics: Dictionary of metric names to values
        mos_score: Current MOS score
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure

    Returns:
        Matplotlib figure

    Example:
        >>> metrics = {
        ...     "communication_clarity_index": 72,
        ...     "effective_meeting_time_pct": 78,
        ...     "cognitive_load_index": 45,
        ... }
        >>> fig = plot_quality_dashboard(metrics, mos_score=3.5)
    """
    fig = plt.figure(figsize=figsize)

    # Layout: 2 rows, 3 columns
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

    # MOS Score gauge (large, top-left spanning 2 columns)
    ax_mos = fig.add_subplot(gs[0, :2])
    _plot_gauge(
        ax_mos,
        mos_score,
        "MOS Score",
        min_val=1,
        max_val=5,
        thresholds=[2, 3, 4],
        colors=["red", "orange", "yellow", "green"],
    )

    # Key metrics (right column)
    ax_metrics = fig.add_subplot(gs[0, 2])
    _plot_metrics_card(ax_metrics, metrics)

    # Bottom row: 3 smaller gauges
    metric_configs = [
        ("communication_clarity_index", "Clarity Index", 0, 100, [40, 60, 80]),
        ("effective_meeting_time_pct", "Meeting Effectiveness", 0, 100, [50, 70, 85]),
        ("cognitive_load_index", "Cognitive Load", 0, 100, [30, 50, 70]),
    ]

    for i, (key, label, min_v, max_v, thresh) in enumerate(metric_configs):
        ax = fig.add_subplot(gs[1, i])
        value = metrics.get(key, 50)
        colors = (
            ["green", "yellow", "orange", "red"]
            if "load" in key.lower()
            else ["red", "orange", "yellow", "green"]
        )
        _plot_gauge(
            ax, value, label, min_val=min_v, max_val=max_v, thresholds=thresh, colors=colors
        )

    fig.suptitle(title, fontsize=16, fontweight="bold", y=0.98)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def _plot_gauge(ax, value, label, min_val=0, max_val=100, thresholds=None, colors=None):
    """Helper to plot a gauge-style visualization."""
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-0.5, 1.5)
    ax.set_aspect("equal")
    ax.axis("off")

    # Normalize value
    norm_value = (value - min_val) / (max_val - min_val)
    angle = np.pi * (1 - norm_value)

    # Draw arc background
    theta = np.linspace(0, np.pi, 100)
    x = np.cos(theta)
    y = np.sin(theta)
    ax.plot(x, y, "lightgray", linewidth=20, solid_capstyle="round")

    # Draw value arc
    theta_val = np.linspace(np.pi, angle, 100)
    x_val = np.cos(theta_val)
    y_val = np.sin(theta_val)

    # Determine color based on thresholds
    if thresholds and colors:
        norm_thresh = [(t - min_val) / (max_val - min_val) for t in thresholds]
        color_idx = sum(norm_value > t for t in norm_thresh)
        color = colors[min(color_idx, len(colors) - 1)]
    else:
        color = "steelblue"

    ax.plot(x_val, y_val, color=color, linewidth=20, solid_capstyle="round")

    # Value text
    ax.text(0, 0.3, f"{value:.1f}", fontsize=24, fontweight="bold", ha="center", va="center")
    ax.text(0, -0.1, label, fontsize=12, ha="center", va="center")

    # Min/max labels
    ax.text(-1.1, -0.1, str(min_val), fontsize=10, ha="center")
    ax.text(1.1, -0.1, str(max_val), fontsize=10, ha="center")


def _plot_metrics_card(ax, metrics):
    """Helper to plot a metrics summary card."""
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # Title
    ax.text(0.5, 0.95, "Key Metrics", fontsize=14, fontweight="bold", ha="center", va="top")

    # Metrics list
    y_pos = 0.8
    for key, value in list(metrics.items())[:5]:
        label = key.replace("_", " ").title()
        if isinstance(value, float):
            value_str = f"{value:.1f}"
        else:
            value_str = str(value)

        ax.text(0.1, y_pos, f"• {label}:", fontsize=10, ha="left", va="center")
        ax.text(0.9, y_pos, value_str, fontsize=10, ha="right", va="center", fontweight="bold")
        y_pos -= 0.15
