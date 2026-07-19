"""
Model Evaluation module for Phase 3 of the TripFare project.

Computes R2, MAE, MSE, RMSE evaluation metrics, ranks models from best to worst,
and generates comparison tables.
"""

from typing import Dict, Any, List
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.base import BaseEstimator


class ModelEvaluator:
    """
    Evaluator class for computing performance metrics across multiple regression models.
    """

    def __init__(self) -> None:
        """Initializes ModelEvaluator."""
        pass

    @staticmethod
    def evaluate_model(
        y_true: pd.Series, y_pred: np.ndarray, model_name: str = "Model"
    ) -> Dict[str, Any]:
        """
        Calculates R2, MAE, MSE, and RMSE evaluation metrics.

        Args:
            y_true: True target values.
            y_pred: Predicted target values.
            model_name: Model label string.

        Returns:
            Dict[str, Any]: Performance metric dictionary.
        """
        r2 = float(r2_score(y_true, y_pred))
        mae = float(mean_absolute_error(y_true, y_pred))
        mse = float(mean_squared_error(y_true, y_pred))
        rmse = float(np.sqrt(mse))

        return {
            "Model": model_name,
            "R2 Score": round(r2, 4),
            "MAE ($)": round(mae, 4),
            "MSE": round(mse, 4),
            "RMSE ($)": round(rmse, 4),
        }

    def evaluate_all(
        self,
        models: Dict[str, BaseEstimator],
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> pd.DataFrame:
        """
        Evaluates a dictionary of trained models on the test dataset and returns a ranked summary table.

        Args:
            models: Dictionary mapping model names to trained model objects.
            X_test: Test feature DataFrame.
            y_test: Test target Series.

        Returns:
            pd.DataFrame: Comparison table sorted by R2 Score descending.
        """
        results = []
        for name, model in models.items():
            preds = model.predict(X_test)
            metrics = self.evaluate_model(y_test, preds, model_name=name)
            results.append(metrics)

        comparison_df = pd.DataFrame(results)
        comparison_df = comparison_df.sort_values(
            by="R2 Score", ascending=False
        ).reset_index(drop=True)

        # Add Rank column
        comparison_df.insert(0, "Rank", range(1, len(comparison_df) + 1))
        return comparison_df
