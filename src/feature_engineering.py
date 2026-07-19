"""
Feature Engineering module for Phase 2 of the TripFare project.

Provides reusable, PEP8-compliant functions and classes for deriving spatial,
temporal, rate, and contextual features from cleaned taxi trip records.
"""

from typing import Tuple
import numpy as np
import pandas as pd


def calculate_haversine_distance(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> pd.Series:
    """
    Calculates the Haversine distance in kilometers between pickup and dropoff coordinates.

    Args:
        lat1: Pickup latitude.
        lon1: Pickup longitude.
        lat2: Dropoff latitude.
        lon2: Dropoff longitude.

    Returns:
        pd.Series: Haversine distance in kilometers.
    """
    # Convert degrees to radians
    phi1, lambda1, phi2, lambda2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dphi = phi2 - phi1
    dlambda = lambda2 - lambda1

    a = (
        np.sin(dphi / 2.0) ** 2
        + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    )
    # Clip values to avoid float precision errors outside [-1, 1]
    a = np.clip(a, 0.0, 1.0)
    c = 2.0 * np.arcsin(np.sqrt(a))
    radius_km = 6371.0
    return pd.Series(c * radius_km, index=lat1.index)


class FeatureEngineer:
    """
    Feature engineering pipeline class for deriving mandatory and domain-specific attributes.
    """

    def __init__(self) -> None:
        """Initializes the FeatureEngineer instance."""
        pass

    def add_spatial_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Derives spatial features including Haversine distance (km & miles).

        Args:
            df: Input DataFrame with pickup/dropoff coordinates.

        Returns:
            pd.DataFrame: DataFrame with spatial features added.
        """
        df_feat = df.copy()
        df_feat["trip_distance_km"] = calculate_haversine_distance(
            df_feat["pickup_latitude"],
            df_feat["pickup_longitude"],
            df_feat["dropoff_latitude"],
            df_feat["dropoff_longitude"],
        )
        # 1 km = 0.621371 miles
        df_feat["trip_distance_miles"] = df_feat["trip_distance_km"] * 0.621371
        return df_feat

    def add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extracts temporal components from pickup and dropoff datetimes.

        Args:
            df: Input DataFrame with datetime columns.

        Returns:
            pd.DataFrame: DataFrame with temporal features added.
        """
        df_feat = df.copy()

        # Ensure datetime format
        pickup_dt = pd.to_datetime(df_feat["tpep_pickup_datetime"])
        dropoff_dt = pd.to_datetime(df_feat["tpep_dropoff_datetime"])

        # Duration in minutes
        df_feat["trip_duration_min"] = (
            dropoff_dt - pickup_dt
        ).dt.total_seconds() / 60.0

        # Datetime components
        df_feat["pickup_hour"] = pickup_dt.dt.hour
        df_feat["pickup_day_name"] = pickup_dt.dt.day_name()
        df_feat["pickup_month"] = pickup_dt.dt.month
        df_feat["pickup_day"] = pickup_dt.dt.day
        df_feat["pickup_year"] = pickup_dt.dt.year
        df_feat["pickup_week"] = pickup_dt.dt.isocalendar().week.astype(int)
        df_feat["pickup_quarter"] = pickup_dt.dt.quarter

        # Categorical / Binary Temporal Indicators
        df_feat["is_weekend"] = np.where(pickup_dt.dt.dayofweek >= 5, 1, 0)
        df_feat["period_am_pm"] = np.where(df_feat["pickup_hour"] < 12, "AM", "PM")

        # Night Ride: 8 PM (20:00) to 6 AM (06:00)
        df_feat["is_night_ride"] = np.where(
            (df_feat["pickup_hour"] >= 20) | (df_feat["pickup_hour"] < 6), 1, 0
        )

        # Rush Hour: Weekday morning peak (7-9 AM) and evening peak (4-7 PM)
        is_weekday = pickup_dt.dt.dayofweek < 5
        is_morning_rush = (df_feat["pickup_hour"] >= 7) & (df_feat["pickup_hour"] <= 9)
        is_evening_rush = (df_feat["pickup_hour"] >= 16) & (df_feat["pickup_hour"] <= 19)
        df_feat["is_rush_hour"] = np.where(
            is_weekday & (is_morning_rush | is_evening_rush), 1, 0
        )

        return df_feat

    def add_rate_and_speed_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes rate ratios and speed metrics safely handling divide-by-zero cases.

        Args:
            df: Input DataFrame containing distance and duration features.

        Returns:
            pd.DataFrame: DataFrame with fare rates and speed metrics.
        """
        df_feat = df.copy()

        # Safe Fare per Mile calculation
        df_feat["fare_per_mile"] = np.where(
            df_feat["trip_distance_miles"] > 0,
            df_feat["fare_amount"] / df_feat["trip_distance_miles"],
            0.0,
        )

        # Safe Fare per Kilometer calculation
        df_feat["fare_per_km"] = np.where(
            df_feat["trip_distance_km"] > 0,
            df_feat["fare_amount"] / df_feat["trip_distance_km"],
            0.0,
        )

        # Safe Fare per Minute calculation
        df_feat["fare_per_minute"] = np.where(
            df_feat["trip_duration_min"] > 0,
            df_feat["fare_amount"] / df_feat["trip_duration_min"],
            0.0,
        )

        # Safe Average Speed in km/h
        duration_hours = df_feat["trip_duration_min"] / 60.0
        df_feat["average_speed_kmh"] = np.where(
            duration_hours > 0, df_feat["trip_distance_km"] / duration_hours, 0.0
        )

        # Domain contextual features: Airport indicator & Total Tax/Surcharges
        df_feat["is_airport_trip"] = np.where(
            df_feat["RatecodeID"].isin([2, 3]), 1, 0
        )
        df_feat["total_tax_and_surcharges"] = (
            df_feat["extra"]
            + df_feat["mta_tax"]
            + df_feat["improvement_surcharge"]
            + df_feat["tolls_amount"]
        )

        return df_feat

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Executes the full feature engineering pipeline.

        Args:
            df: Cleaned input DataFrame.

        Returns:
            pd.DataFrame: Engineered DataFrame containing all new features.
        """
        df_engineered = self.add_spatial_features(df)
        df_engineered = self.add_temporal_features(df_engineered)
        df_engineered = self.add_rate_and_speed_metrics(df_engineered)
        return df_engineered
