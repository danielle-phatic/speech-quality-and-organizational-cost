"""Feature selection pipeline.

Provides feature selection methods including correlation-based filtering,
importance-based selection, and variance thresholding.

Example:
    >>> from speech_quality.features.selection import FeatureSelector
    >>> selector = FeatureSelector()
    >>> X_selected = selector.fit_transform(X, y, feature_names)
"""

import numpy as np
import pandas as pd
import structlog
from scipy import stats
from sklearn.feature_selection import (
    VarianceThreshold,
    mutual_info_regression,
)

logger = structlog.get_logger()


class FeatureSelector:
    """Feature selection for MOS prediction models."""

    def __init__(
        self,
        correlation_threshold: float = 0.95,
        variance_threshold: float = 0.01,
        importance_threshold: float = 0.001,
    ):
        """Initialize feature selector.

        Args:
            correlation_threshold: Remove features with correlation above this
            variance_threshold: Remove features with variance below this
            importance_threshold: Keep features with importance above this
        """
        self.correlation_threshold = correlation_threshold
        self.variance_threshold = variance_threshold
        self.importance_threshold = importance_threshold

        self.selected_features_: list[str] = []
        self.removed_features_: dict[str, list[str]] = {
            "low_variance": [],
            "high_correlation": [],
            "low_importance": [],
        }

    def remove_low_variance(
        self,
        X: np.ndarray,
        feature_names: list[str],
    ) -> tuple[np.ndarray, list[str]]:
        """Remove features with low variance.

        Args:
            X: Feature matrix
            feature_names: List of feature names

        Returns:
            Tuple of (filtered X, filtered feature names)

        Example:
            >>> X_filtered, names = selector.remove_low_variance(X, features)
        """
        selector = VarianceThreshold(threshold=self.variance_threshold)
        X_filtered = selector.fit_transform(X)

        mask = selector.get_support()
        kept_features = [f for f, m in zip(feature_names, mask, strict=True) if m]
        removed = [f for f, m in zip(feature_names, mask, strict=True) if not m]

        self.removed_features_["low_variance"] = removed

        logger.info(
            "low_variance_removal",
            removed_count=len(removed),
            removed_features=removed[:5] if removed else [],
        )

        return X_filtered, kept_features

    def remove_high_correlation(
        self,
        X: np.ndarray,
        feature_names: list[str],
    ) -> tuple[np.ndarray, list[str]]:
        """Remove highly correlated features.

        Keeps the first feature in each correlated pair (by order in feature_names).

        Args:
            X: Feature matrix
            feature_names: List of feature names

        Returns:
            Tuple of (filtered X, filtered feature names)

        Example:
            >>> X_filtered, names = selector.remove_high_correlation(X, features)
        """
        df = pd.DataFrame(X, columns=feature_names)
        corr_matrix = df.corr().abs()

        # Find pairs above threshold
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

        to_drop = set()
        for col in upper.columns:
            high_corr_cols = upper.index[upper[col] > self.correlation_threshold].tolist()
            for other_col in high_corr_cols:
                # Drop the one that comes later in the list
                if feature_names.index(other_col) > feature_names.index(col):
                    to_drop.add(other_col)
                else:
                    to_drop.add(col)

        kept_features = [f for f in feature_names if f not in to_drop]
        self.removed_features_["high_correlation"] = list(to_drop)

        # Get indices of kept features
        kept_indices = [feature_names.index(f) for f in kept_features]
        X_filtered = X[:, kept_indices]

        logger.info(
            "high_correlation_removal",
            threshold=self.correlation_threshold,
            removed_count=len(to_drop),
            removed_features=list(to_drop)[:5] if to_drop else [],
        )

        return X_filtered, kept_features

    def select_by_importance(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str],
        model=None,
    ) -> tuple[np.ndarray, list[str]]:
        """Select features based on model importance.

        Args:
            X: Feature matrix
            y: Target values
            feature_names: List of feature names
            model: Fitted model with feature_importances_ attribute

        Returns:
            Tuple of (filtered X, filtered feature names)

        Example:
            >>> X_filtered, names = selector.select_by_importance(X, y, features, model)
        """
        if model is None:
            # Use XGBoost as default
            import xgboost as xgb

            model = xgb.XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            model.fit(X, y)

        importance = model.feature_importances_

        # Select features above threshold
        mask = importance >= self.importance_threshold
        kept_features = [f for f, m in zip(feature_names, mask, strict=True) if m]
        removed = [f for f, m in zip(feature_names, mask, strict=True) if not m]

        self.removed_features_["low_importance"] = removed

        X_filtered = X[:, mask]

        logger.info(
            "importance_selection",
            threshold=self.importance_threshold,
            kept_count=len(kept_features),
            removed_count=len(removed),
        )

        return X_filtered, kept_features

    def get_mutual_information(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str],
        n_neighbors: int = 3,
    ) -> pd.DataFrame:
        """Calculate mutual information between features and target.

        Args:
            X: Feature matrix
            y: Target values
            feature_names: List of feature names
            n_neighbors: Number of neighbors for MI estimation

        Returns:
            DataFrame with features and their MI scores

        Example:
            >>> mi_df = selector.get_mutual_information(X, y, features)
            >>> print(mi_df.head(10))
        """
        mi_scores = mutual_info_regression(X, y, n_neighbors=n_neighbors, random_state=42)

        mi_df = pd.DataFrame(
            {
                "feature": feature_names,
                "mutual_information": mi_scores,
            }
        )
        mi_df = mi_df.sort_values("mutual_information", ascending=False)

        return mi_df

    def get_correlation_with_target(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str],
    ) -> pd.DataFrame:
        """Calculate Pearson correlation between features and target.

        Args:
            X: Feature matrix
            y: Target values
            feature_names: List of feature names

        Returns:
            DataFrame with features and their correlations

        Example:
            >>> corr_df = selector.get_correlation_with_target(X, y, features)
        """
        correlations = []
        for i, feature in enumerate(feature_names):
            r, p = stats.pearsonr(X[:, i], y)
            correlations.append(
                {
                    "feature": feature,
                    "correlation": r,
                    "abs_correlation": abs(r),
                    "p_value": p,
                }
            )

        corr_df = pd.DataFrame(correlations)
        corr_df = corr_df.sort_values("abs_correlation", ascending=False)

        return corr_df

    def fit_transform(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str],
        apply_variance: bool = True,
        apply_correlation: bool = True,
        apply_importance: bool = False,
    ) -> tuple[np.ndarray, list[str]]:
        """Apply feature selection pipeline.

        Args:
            X: Feature matrix
            y: Target values
            feature_names: List of feature names
            apply_variance: Apply variance threshold
            apply_correlation: Apply correlation removal
            apply_importance: Apply importance-based selection

        Returns:
            Tuple of (selected X, selected feature names)

        Example:
            >>> X_sel, features_sel = selector.fit_transform(X, y, feature_names)
        """
        current_X = X.copy()
        current_features = list(feature_names)

        logger.info("starting_feature_selection", n_features=len(current_features))

        if apply_variance:
            current_X, current_features = self.remove_low_variance(current_X, current_features)

        if apply_correlation:
            current_X, current_features = self.remove_high_correlation(current_X, current_features)

        if apply_importance:
            current_X, current_features = self.select_by_importance(current_X, y, current_features)

        self.selected_features_ = current_features

        logger.info(
            "feature_selection_complete",
            original_features=len(feature_names),
            selected_features=len(current_features),
            reduction_pct=round((1 - len(current_features) / len(feature_names)) * 100, 1),
        )

        return current_X, current_features

    def get_selection_report(self) -> dict[str, any]:
        """Get summary report of feature selection.

        Returns:
            Dictionary with selection statistics

        Example:
            >>> report = selector.get_selection_report()
            >>> print(f"Selected {report['n_selected']} features")
        """
        total_removed = sum(len(v) for v in self.removed_features_.values())

        return {
            "n_selected": len(self.selected_features_),
            "n_removed_total": total_removed,
            "removed_low_variance": self.removed_features_["low_variance"],
            "removed_high_correlation": self.removed_features_["high_correlation"],
            "removed_low_importance": self.removed_features_["low_importance"],
            "selected_features": self.selected_features_,
        }


def quick_select(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    correlation_threshold: float = 0.95,
) -> tuple[np.ndarray, list[str]]:
    """Quick feature selection with sensible defaults.

    Args:
        X: Feature matrix
        y: Target values
        feature_names: List of feature names
        correlation_threshold: Correlation threshold for removal

    Returns:
        Tuple of (selected X, selected feature names)

    Example:
        >>> X_sel, features_sel = quick_select(X_train, y_train, feature_names)
    """
    selector = FeatureSelector(correlation_threshold=correlation_threshold)
    return selector.fit_transform(
        X,
        y,
        feature_names,
        apply_variance=True,
        apply_correlation=True,
        apply_importance=False,
    )
