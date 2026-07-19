"""
Data Transformation module for Phase 3 of the TripFare project.

Provides outlier detection/filtering, skewness transformation (log1p),
categorical one-hot encoding, and feature/target matrix preparation for machine learning.
"""

from typing import Tuple, List, Optional
import pandas as pd
import numpy as np


class DataTransformer:
    """
    Transformer class responsible for data cleaning, outlier filtering, skewness reduction,
    categorical encoding, and preparing feature matrix X and target y for ML modeling.
    """

    def __init__(self, target_column: str = "total_amount") -> None:
        """
        Initializes DataTransformer with target column name.

        Args:
            target_column: Target variable name.
        """
        self.target_column = target_column
        self.encoder_columns: List[str] = []

    def treat_outliers(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
        """
        Removes invalid records, coordinate anomalies outside NYC bounds, and extreme target/duration outliers.

        Args:
            df: Input DataFrame.

        Returns:
            Tuple[pd.DataFrame, int]: Filtered DataFrame and number of removed outlier rows.
        """
        initial_rows = len(df)

        mask = (
            (df[self.target_column] > 0)
            & (df[self.target_column] <= 250)
            & (df["trip_duration_min"] > 0)
            & (df["trip_duration_min"] <= 180)
            & (df["average_speed_kmh"] <= 120)
            & (df["pickup_latitude"].between(40.4, 41.2))
            & (df["pickup_longitude"].between(-74.5, -73.5))
            & (df["dropoff_latitude"].between(40.4, 41.2))
            & (df["dropoff_longitude"].between(-74.5, -73.5))
        )

        df_clean = df[mask].copy()
        removed_count = initial_rows - len(df_clean)
        return df_clean, removed_count

    def apply_log_transformations(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies log1p transformation to right-skewed continuous numerical features.

        Args:
            df: Input DataFrame.

        Returns:
            pd.DataFrame: DataFrame with log-transformed features added.
        """
        df_trans = df.copy()
        df_trans["log_trip_distance_km"] = np.log1p(df_trans["trip_distance_km"])
        df_trans["log_trip_duration_min"] = np.log1p(df_trans["trip_duration_min"])
        return df_trans

    def prepare_features_and_target(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Drops non-predictive, redundant, or target-leakage columns, encodes categoricals,
        and produces feature matrix X and target y.

        Args:
            df: Cleaned and transformed DataFrame.

        Returns:
            Tuple[pd.DataFrame, pd.Series]: Feature DataFrame X and Target Series y.
        """
        df_ml = df.copy()

        # Columns to drop to prevent target leakage and remove non-predictive metadata
        drop_cols = [
            "fare_amount",
            "extra",
            "mta_tax",
            "tip_amount",
            "tolls_amount",
            "improvement_surcharge",
            "total_tax_and_surcharges",
            "fare_per_mile",
            "fare_per_km",
            "fare_per_minute",
            "tpep_pickup_datetime",
            "tpep_dropoff_datetime",
            "pickup_year",
            "trip_distance_miles",
            self.target_column,
        ]

        existing_drop_cols = [c for c in drop_cols if c in df_ml.columns]
        y = df_ml[self.target_column].copy()
        X_raw = df_ml.drop(columns=existing_drop_cols)

        # Categorical columns to encode
        cat_cols = [
            "VendorID",
            "RatecodeID",
            "payment_type",
            "pickup_day_name",
            "period_am_pm",
            "store_and_fwd_flag",
        ]
        existing_cat_cols = [c for c in cat_cols if c in X_raw.columns]

        X_encoded = pd.get_dummies(
            X_raw, columns=existing_cat_cols, drop_first=True, dtype=int
        )

        return X_encoded, y
