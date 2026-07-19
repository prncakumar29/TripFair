"""
Feature Selection module for Phase 3 of the TripFare project.

Provides correlation analysis and tree-based Feature Importance ranking
using Random Forest Regressors to identify the most predictive attributes.
"""

from typing import List, Tuple
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor


class FeatureSelector:
    """
    Class responsible for calculating correlation and tree-based feature importance rankings.
    """

    def __init__(self, n_estimators: int = 50, random_state: int = 42) -> None:
        """
        Initializes FeatureSelector.

        Args:
            n_estimators: Number of trees for Random Forest feature ranking.
            random_state: Seed for reproducibility.
        """
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.feature_importances_: Optional[pd.DataFrame] = None

    def compute_target_correlations(
        self, X: pd.DataFrame, y: pd.Series
    ) -> pd.Series:
        """
        Computes Pearson correlation coefficient of each feature with the target.

        Args:
            X: Feature matrix DataFrame.
            y: Target variable Series.

        Returns:
            pd.Series: Correlation values sorted by absolute magnitude.
        """
        correlations = X.apply(lambda col: col.corr(y))
        sorted_corrs = correlations.reindex(
            correlations.abs().sort_values(ascending=False).index
        )
        return sorted_corrs

    def compute_feature_importance(
        self, X: pd.DataFrame, y: pd.Series, max_depth: int = 15
    ) -> pd.DataFrame:
        """
        Fits a Random Forest Regressor to compute Gini feature importance scores.

        Args:
            X: Feature matrix DataFrame.
            y: Target variable Series.
            max_depth: Maximum tree depth for fast importance computation.

        Returns:
            pd.DataFrame: Table of feature names and importance percentages sorted descending.
        """
        rf = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=max_depth,
            random_state=self.random_state,
            n_jobs=-1,
        )
        rf.fit(X, y)

        importances = rf.feature_importances_
        imp_df = pd.DataFrame(
            {"Feature": X.columns, "Importance": importances}
        ).sort_values(by="Importance", ascending=False)

        imp_df["Importance_Pct"] = (imp_df["Importance"] * 100).round(2)
        self.feature_importances_ = imp_df.reset_index(drop=True)
        return self.feature_importances_
