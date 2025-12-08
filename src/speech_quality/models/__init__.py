"""Models module for MOS prediction.

Provides regression models and optimization utilities for
Mean Opinion Score prediction.

Example:
    >>> from speech_quality.models import MOSPredictor, ModelOptimizer
    >>> predictor = MOSPredictor(model_type="xgboost")
    >>> predictor.train(X_train, y_train)
"""

from speech_quality.models.mos_regression import MOSPredictor
from speech_quality.models.optimization import (
    LIGHTGBM_PARAM_GRID,
    XGBOOST_PARAM_GRID,
    ModelOptimizer,
    quick_optimize,
)

__all__ = [
    "MOSPredictor",
    "ModelOptimizer",
    "quick_optimize",
    "XGBOOST_PARAM_GRID",
    "LIGHTGBM_PARAM_GRID",
]
