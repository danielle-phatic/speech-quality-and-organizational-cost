"""Visualization module for speech quality analysis.

Provides comprehensive visualization functions for:
- Feature distributions and correlations
- Audio spectrograms and waveforms
- Model performance and predictions
- Business impact metrics and dashboards

Example:
    >>> from speech_quality.visualization import (
    ...     plot_feature_importance,
    ...     plot_spectrogram_comparison,
    ...     plot_prediction_scatter,
    ...     plot_mos_business_impact,
    ... )
"""

from speech_quality.visualization.audio import (
    load_audio_for_visualization,
    plot_degradation_grid,
    plot_frequency_response,
    plot_mel_spectrogram,
    plot_spectrogram,
    plot_spectrogram_comparison,
    plot_waveform,
)
from speech_quality.visualization.business import (
    plot_cost_breakdown,
    plot_mos_business_impact,
    plot_quality_dashboard,
    plot_roi_improvement,
)
from speech_quality.visualization.features import (
    get_highly_correlated_features,
    plot_boxplots_by_category,
    plot_correlation_matrix,
    plot_feature_distributions,
    plot_feature_importance,
    plot_feature_target_correlation,
)
from speech_quality.visualization.model import (
    plot_cv_results,
    plot_error_by_mos_range,
    plot_learning_curves,
    plot_model_comparison,
    plot_prediction_scatter,
    plot_residuals,
)

__all__ = [
    # Features
    "plot_feature_distributions",
    "plot_correlation_matrix",
    "plot_feature_importance",
    "plot_feature_target_correlation",
    "plot_boxplots_by_category",
    "get_highly_correlated_features",
    # Audio
    "plot_waveform",
    "plot_spectrogram",
    "plot_mel_spectrogram",
    "plot_spectrogram_comparison",
    "plot_frequency_response",
    "plot_degradation_grid",
    "load_audio_for_visualization",
    # Model
    "plot_prediction_scatter",
    "plot_residuals",
    "plot_learning_curves",
    "plot_cv_results",
    "plot_model_comparison",
    "plot_error_by_mos_range",
    # Business
    "plot_mos_business_impact",
    "plot_cost_breakdown",
    "plot_roi_improvement",
    "plot_quality_dashboard",
]
