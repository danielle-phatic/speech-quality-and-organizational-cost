"""MOS prediction regression models.

Implements multiple regression models for predicting Mean Opinion Score (MOS)
from audio features using scikit-learn, XGBoost, and LightGBM.

Example:
    >>> from speech_quality.models.mos_regression import MOSPredictor
    >>> predictor = MOSPredictor()
    >>> predictor.train(X_train, y_train)
    >>> predictions = predictor.predict(X_test)
"""

import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import structlog
import xgboost as xgb
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.base import clone
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

logger = structlog.get_logger()


class MOSPredictor:
    """MOS prediction using multiple regression models."""

    def __init__(self, model_type: str = "xgboost"):
        """Initialize MOS predictor.

        Args:
            model_type: 'linear', 'random_forest', 'xgboost', or 'lightgbm'
        """
        self.model_type = model_type
        self.model = self._create_model(model_type)
        self.scaler = StandardScaler()
        self.is_fitted = False

    def _create_model(self, model_type: str):
        """Create model based on type.

        Args:
            model_type: Type of model

        Returns:
            Model instance
        """
        if model_type == "linear":
            return LinearRegression()
        elif model_type == "random_forest":
            return RandomForestRegressor(
                n_estimators=200, max_depth=15, min_samples_split=5, random_state=42, n_jobs=-1
            )
        elif model_type == "xgboost":
            return xgb.XGBRegressor(
                n_estimators=1000,  # Set high, early stopping finds optimal
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                early_stopping_rounds=50,
                random_state=42,
                n_jobs=-1,
            )
        elif model_type == "lightgbm":
            return lgb.LGBMRegressor(
                n_estimators=1000,  # Set high, early stopping finds optimal
                max_depth=6,
                learning_rate=0.1,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                early_stopping_rounds=50,
                random_state=42,
                n_jobs=-1,
                verbose=-1,  # Suppress warnings
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Train MOS prediction model.

        Args:
            X_train: Training features
            y_train: Training MOS scores
            X_val: Validation features (optional)
            y_val: Validation MOS scores (optional)

        Returns:
            Training metrics

        Example:
            >>> predictor = MOSPredictor("xgboost")
            >>> metrics = predictor.train(X_train, y_train, X_val, y_val)
            >>> print(f"Training RMSE: {metrics['train_rmse']:.3f}")
        """
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)

        # Train model
        logger.info("training_model", model_type=self.model_type, num_samples=len(X_train))

        if self.model_type in ["xgboost", "lightgbm"] and X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            # XGBoost accepts verbose in fit(), LightGBM uses verbose in constructor
            if self.model_type == "xgboost":
                self.model.fit(
                    X_train_scaled,
                    y_train,
                    eval_set=[(X_val_scaled, y_val)],
                    verbose=False,
                )
            else:  # lightgbm
                self.model.fit(
                    X_train_scaled,
                    y_train,
                    eval_set=[(X_val_scaled, y_val)],
                )
        else:
            self.model.fit(X_train_scaled, y_train)

        self.is_fitted = True

        # Evaluate on training set
        y_train_pred = self.model.predict(X_train_scaled)
        train_metrics = self._calculate_metrics(y_train, y_train_pred, "train")

        # Evaluate on validation set if provided
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            y_val_pred = self.model.predict(X_val_scaled)
            val_metrics = self._calculate_metrics(y_val, y_val_pred, "val")
            train_metrics.update(val_metrics)

        logger.info("training_complete", **train_metrics)

        return train_metrics

    def _calculate_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray, prefix: str = ""
    ) -> dict[str, float]:
        """Calculate regression metrics.

        Args:
            y_true: True MOS scores
            y_pred: Predicted MOS scores
            prefix: Prefix for metric names

        Returns:
            Dictionary of metrics
        """
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        corr, _ = pearsonr(y_true, y_pred)

        metrics = {
            f"{prefix}_rmse": float(rmse),
            f"{prefix}_mae": float(mae),
            f"{prefix}_r2": float(r2),
            f"{prefix}_correlation": float(corr),
        }

        return metrics

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict MOS scores.

        Args:
            X: Feature matrix

        Returns:
            Predicted MOS scores (clipped to 1-5 range)

        Example:
            >>> predictions = predictor.predict(X_test)
            >>> print(f"Mean predicted MOS: {predictions.mean():.2f}")
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call train() first.")

        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)

        # Clip to valid MOS range
        predictions = np.clip(predictions, 1.0, 5.0)

        return predictions

    def cross_validate(self, X: np.ndarray, y: np.ndarray, cv: int = 5) -> dict[str, float]:
        """Perform cross-validation.

        Args:
            X: Feature matrix
            y: MOS scores
            cv: Number of folds

        Returns:
            Cross-validation metrics

        Example:
            >>> cv_metrics = predictor.cross_validate(X, y, cv=5)
            >>> print(f"CV RMSE: {cv_metrics['cv_rmse_mean']:.3f} ± {cv_metrics['cv_rmse_std']:.3f}")
        """
        X_scaled = self.scaler.fit_transform(X)

        # Clone model and disable early stopping for CV
        # (sklearn's cross_val_score doesn't support eval_set required for early stopping)
        cv_model = clone(self.model)
        if hasattr(cv_model, "early_stopping_rounds"):
            cv_model.set_params(early_stopping_rounds=None)

        # Cross-validation
        cv_scores = cross_val_score(
            cv_model, X_scaled, y, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1
        )

        rmse_scores = -cv_scores  # Convert from negative

        metrics = {
            "cv_rmse_mean": float(np.mean(rmse_scores)),
            "cv_rmse_std": float(np.std(rmse_scores)),
            "cv_rmse_min": float(np.min(rmse_scores)),
            "cv_rmse_max": float(np.max(rmse_scores)),
        }

        logger.info("cross_validation_complete", **metrics)

        return metrics

    def get_feature_importance(self, feature_names: list | None = None) -> pd.DataFrame:
        """Get feature importance for tree-based models.

        Args:
            feature_names: Names of features

        Returns:
            DataFrame with feature importance

        Example:
            >>> importance = predictor.get_feature_importance(feature_names)
            >>> print(importance.head(10))
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call train() first.")

        if self.model_type in ["random_forest", "xgboost", "lightgbm"]:
            importance = self.model.feature_importances_

            if feature_names is None:
                feature_names = [f"feature_{i}" for i in range(len(importance))]

            df = pd.DataFrame({"feature": feature_names, "importance": importance})
            df = df.sort_values("importance", ascending=False).reset_index(drop=True)

            return df
        else:
            logger.warning("feature_importance_not_available", model_type=self.model_type)
            return pd.DataFrame()

    def save(self, model_path: Path) -> None:
        """Save model and scaler.

        Args:
            model_path: Path to save model
        """
        model_path.parent.mkdir(parents=True, exist_ok=True)

        model_data = {"model": self.model, "scaler": self.scaler, "model_type": self.model_type}

        with open(model_path, "wb") as f:
            pickle.dump(model_data, f)

        logger.info("model_saved", path=str(model_path))

    @classmethod
    def load(cls, model_path: Path) -> "MOSPredictor":
        """Load model from file.

        Args:
            model_path: Path to model file

        Returns:
            Loaded MOSPredictor instance
        """
        with open(model_path, "rb") as f:
            model_data = pickle.load(f)

        predictor = cls(model_type=model_data["model_type"])
        predictor.model = model_data["model"]
        predictor.scaler = model_data["scaler"]
        predictor.is_fitted = True

        logger.info("model_loaded", path=str(model_path))

        return predictor
