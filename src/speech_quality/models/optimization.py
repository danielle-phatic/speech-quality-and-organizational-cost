"""Model optimization and hyperparameter tuning.

Provides hyperparameter optimization using GridSearchCV and Optuna,
along with learning curve generation and model selection utilities.

Example:
    >>> from speech_quality.models.optimization import ModelOptimizer
    >>> optimizer = ModelOptimizer()
    >>> best_params = optimizer.grid_search(X_train, y_train)
"""

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import structlog
import xgboost as xgb
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    cross_val_score,
    learning_curve,
)

logger = structlog.get_logger()


# Default parameter grids
XGBOOST_PARAM_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 5, 7, 9],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "subsample": [0.7, 0.8, 0.9],
    "colsample_bytree": [0.7, 0.8, 0.9],
    "min_child_weight": [1, 3, 5],
}

XGBOOST_PARAM_GRID_SMALL = {
    "n_estimators": [100, 200],
    "max_depth": [4, 6, 8],
    "learning_rate": [0.05, 0.1],
    "subsample": [0.8],
    "colsample_bytree": [0.8],
}

LIGHTGBM_PARAM_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 5, 7, -1],
    "learning_rate": [0.01, 0.05, 0.1],
    "num_leaves": [15, 31, 63],
    "subsample": [0.7, 0.8, 0.9],
    "colsample_bytree": [0.7, 0.8, 0.9],
}


class ModelOptimizer:
    """Hyperparameter optimization for MOS prediction models."""

    def __init__(self, random_state: int = 42, n_jobs: int = -1):
        """Initialize model optimizer.

        Args:
            random_state: Random seed for reproducibility
            n_jobs: Number of parallel jobs (-1 for all cores)
        """
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.best_estimator_ = None
        self.best_params_ = None
        self.cv_results_ = None

    def grid_search(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model_type: str = "xgboost",
        param_grid: dict[str, list] | None = None,
        cv: int = 5,
        scoring: str = "neg_root_mean_squared_error",
        verbose: int = 1,
    ) -> dict[str, Any]:
        """Perform grid search hyperparameter optimization.

        Args:
            X: Feature matrix
            y: Target values
            model_type: 'xgboost' or 'lightgbm'
            param_grid: Parameter grid (uses default if None)
            cv: Number of cross-validation folds
            scoring: Scoring metric
            verbose: Verbosity level

        Returns:
            Dictionary with best parameters and results

        Example:
            >>> optimizer = ModelOptimizer()
            >>> results = optimizer.grid_search(X_train, y_train)
            >>> print(f"Best RMSE: {-results['best_score']:.4f}")
        """
        # Get default param grid if not provided
        if param_grid is None:
            param_grid = (
                XGBOOST_PARAM_GRID_SMALL if model_type == "xgboost" else LIGHTGBM_PARAM_GRID
            )

        # Create base model
        if model_type == "xgboost":
            base_model = xgb.XGBRegressor(
                random_state=self.random_state,
                n_jobs=self.n_jobs,
            )
        elif model_type == "lightgbm":
            base_model = lgb.LGBMRegressor(
                random_state=self.random_state,
                n_jobs=self.n_jobs,
                verbose=-1,
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        logger.info(
            "starting_grid_search",
            model_type=model_type,
            param_combinations=np.prod([len(v) for v in param_grid.values()]),
            cv_folds=cv,
        )

        # Perform grid search
        grid_search = GridSearchCV(
            base_model,
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=self.n_jobs,
            verbose=verbose,
            return_train_score=True,
        )

        grid_search.fit(X, y)

        self.best_estimator_ = grid_search.best_estimator_
        self.best_params_ = grid_search.best_params_
        self.cv_results_ = pd.DataFrame(grid_search.cv_results_)

        results = {
            "best_params": grid_search.best_params_,
            "best_score": grid_search.best_score_,
            "cv_results": self.cv_results_,
            "best_estimator": self.best_estimator_,
        }

        logger.info(
            "grid_search_complete",
            best_score=grid_search.best_score_,
            best_params=grid_search.best_params_,
        )

        return results

    def randomized_search(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model_type: str = "xgboost",
        param_distributions: dict | None = None,
        n_iter: int = 50,
        cv: int = 5,
        scoring: str = "neg_root_mean_squared_error",
        verbose: int = 1,
    ) -> dict[str, Any]:
        """Perform randomized search hyperparameter optimization.

        Args:
            X: Feature matrix
            y: Target values
            model_type: 'xgboost' or 'lightgbm'
            param_distributions: Parameter distributions
            n_iter: Number of parameter settings sampled
            cv: Number of cross-validation folds
            scoring: Scoring metric
            verbose: Verbosity level

        Returns:
            Dictionary with best parameters and results

        Example:
            >>> results = optimizer.randomized_search(X_train, y_train, n_iter=100)
        """
        if param_distributions is None:
            param_distributions = (
                XGBOOST_PARAM_GRID if model_type == "xgboost" else LIGHTGBM_PARAM_GRID
            )

        if model_type == "xgboost":
            base_model = xgb.XGBRegressor(
                random_state=self.random_state,
                n_jobs=self.n_jobs,
            )
        else:
            base_model = lgb.LGBMRegressor(
                random_state=self.random_state,
                n_jobs=self.n_jobs,
                verbose=-1,
            )

        logger.info(
            "starting_randomized_search",
            model_type=model_type,
            n_iter=n_iter,
            cv_folds=cv,
        )

        random_search = RandomizedSearchCV(
            base_model,
            param_distributions,
            n_iter=n_iter,
            cv=cv,
            scoring=scoring,
            n_jobs=self.n_jobs,
            verbose=verbose,
            random_state=self.random_state,
            return_train_score=True,
        )

        random_search.fit(X, y)

        self.best_estimator_ = random_search.best_estimator_
        self.best_params_ = random_search.best_params_
        self.cv_results_ = pd.DataFrame(random_search.cv_results_)

        results = {
            "best_params": random_search.best_params_,
            "best_score": random_search.best_score_,
            "cv_results": self.cv_results_,
            "best_estimator": self.best_estimator_,
        }

        logger.info(
            "randomized_search_complete",
            best_score=random_search.best_score_,
            best_params=random_search.best_params_,
        )

        return results

    def generate_learning_curves(
        self,
        model,
        X: np.ndarray,
        y: np.ndarray,
        train_sizes: np.ndarray = None,
        cv: int = 5,
        scoring: str = "neg_root_mean_squared_error",
    ) -> dict[str, np.ndarray]:
        """Generate learning curves for a model.

        Args:
            model: Scikit-learn compatible model
            X: Feature matrix
            y: Target values
            train_sizes: Training set sizes to evaluate
            cv: Number of cross-validation folds
            scoring: Scoring metric

        Returns:
            Dictionary with train_sizes, train_scores, test_scores

        Example:
            >>> curves = optimizer.generate_learning_curves(model, X, y)
            >>> plt.plot(curves['train_sizes'], -curves['test_scores'].mean(axis=1))
        """
        if train_sizes is None:
            train_sizes = np.linspace(0.1, 1.0, 10)

        logger.info("generating_learning_curves", n_sizes=len(train_sizes))

        train_sizes_abs, train_scores, test_scores = learning_curve(
            model,
            X,
            y,
            train_sizes=train_sizes,
            cv=cv,
            scoring=scoring,
            n_jobs=self.n_jobs,
        )

        return {
            "train_sizes": train_sizes_abs,
            "train_scores": train_scores,
            "test_scores": test_scores,
            "train_mean": np.mean(train_scores, axis=1),
            "train_std": np.std(train_scores, axis=1),
            "test_mean": np.mean(test_scores, axis=1),
            "test_std": np.std(test_scores, axis=1),
        }

    def compare_models(
        self,
        X: np.ndarray,
        y: np.ndarray,
        models: dict[str, Any] = None,
        cv: int = 5,
        scoring: str = "neg_root_mean_squared_error",
    ) -> pd.DataFrame:
        """Compare multiple models using cross-validation.

        Args:
            X: Feature matrix
            y: Target values
            models: Dictionary of {name: model} pairs
            cv: Number of cross-validation folds
            scoring: Scoring metric

        Returns:
            DataFrame with comparison results

        Example:
            >>> models = {"XGBoost": xgb_model, "LightGBM": lgb_model}
            >>> comparison = optimizer.compare_models(X, y, models)
        """
        if models is None:
            models = {
                "XGBoost": xgb.XGBRegressor(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=self.random_state,
                    n_jobs=self.n_jobs,
                ),
                "LightGBM": lgb.LGBMRegressor(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=self.random_state,
                    n_jobs=self.n_jobs,
                    verbose=-1,
                ),
            }

        results = []
        for name, model in models.items():
            logger.info("evaluating_model", model=name)

            scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=self.n_jobs)

            # Convert from negative to positive (for RMSE)
            if "neg" in scoring:
                scores = -scores

            results.append(
                {
                    "model": name,
                    "mean_score": np.mean(scores),
                    "std_score": np.std(scores),
                    "min_score": np.min(scores),
                    "max_score": np.max(scores),
                    "cv_scores": scores,
                }
            )

        comparison_df = pd.DataFrame(results)
        comparison_df = comparison_df.sort_values("mean_score")

        logger.info(
            "model_comparison_complete",
            best_model=comparison_df.iloc[0]["model"],
            best_score=comparison_df.iloc[0]["mean_score"],
        )

        return comparison_df

    def get_top_params(self, n_top: int = 5) -> pd.DataFrame:
        """Get top N parameter combinations from CV results.

        Args:
            n_top: Number of top results to return

        Returns:
            DataFrame with top parameter combinations

        Example:
            >>> top_params = optimizer.get_top_params(n_top=10)
        """
        if self.cv_results_ is None:
            raise ValueError("No CV results available. Run grid_search first.")

        results = self.cv_results_.copy()
        results = results.sort_values("rank_test_score").head(n_top)

        # Select relevant columns
        param_cols = [c for c in results.columns if c.startswith("param_")]
        metric_cols = ["mean_test_score", "std_test_score", "mean_train_score", "rank_test_score"]

        return results[param_cols + metric_cols]


def quick_optimize(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_type: str = "xgboost",
    cv: int = 5,
) -> tuple[Any, dict[str, Any]]:
    """Quick optimization with sensible defaults.

    Args:
        X_train: Training features
        y_train: Training targets
        model_type: 'xgboost' or 'lightgbm'
        cv: Number of CV folds

    Returns:
        Tuple of (best_model, best_params)

    Example:
        >>> model, params = quick_optimize(X_train, y_train)
        >>> predictions = model.predict(X_test)
    """
    optimizer = ModelOptimizer()
    results = optimizer.grid_search(
        X_train,
        y_train,
        model_type=model_type,
        cv=cv,
    )
    return results["best_estimator"], results["best_params"]
