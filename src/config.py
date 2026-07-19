"""
Configuration module for the TripFare project.

This module defines global constants, file paths, feature specifications,
and hyperparameters used across preprocessing, training, evaluation, and inference pipelines.
"""

from pathlib import Path
from typing import List, Dict, Any

# Root Project Directory
BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Data Directories
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
SAMPLE_DATA_DIR: Path = DATA_DIR / "sample"

# Model & Report Artifact Directories
MODELS_DIR: Path = BASE_DIR / "models"
REPORTS_DIR: Path = BASE_DIR / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
OUTPUTS_DIR: Path = REPORTS_DIR / "outputs"

# Data File Paths (Placeholders for Phase 1)
RAW_DATA_PATH: Path = RAW_DATA_DIR / "taxi_fare.csv"
PROCESSED_DATA_PATH: Path = PROCESSED_DATA_DIR / "clean_taxi_fare.csv"
SAMPLE_DATA_PATH: Path = SAMPLE_DATA_DIR / "taxi_fare_sample.csv"

# Model Artifact Paths
BEST_MODEL_PATH: Path = MODELS_DIR / "tripfare_best_model.pkl"
SCALER_PATH: Path = MODELS_DIR / "feature_scaler.pkl"

# Feature Column Specifications Placeholder
TARGET_COLUMN: str = "fare_amount"
DATETIME_COLUMN: str = "pickup_datetime"
GEOLOCATION_COLUMNS: List[str] = [
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
]
NUMERICAL_FEATURES: List[str] = ["passenger_count", "trip_distance_km"]
CATEGORICAL_FEATURES: List[str] = ["pickup_hour", "day_of_week", "is_weekend"]

# Global Model Hyperparameters & Training Settings
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
CROSS_VALIDATION_FOLDS: int = 5


class Config:
    """
    Configuration manager class for environment settings.
    """

    @staticmethod
    def get_summary() -> Dict[str, Any]:
        """
        Returns a dictionary summary of critical path configurations.
        """
        return {
            "base_dir": str(BASE_DIR),
            "raw_data_dir": str(RAW_DATA_DIR),
            "processed_data_dir": str(PROCESSED_DATA_DIR),
            "models_dir": str(MODELS_DIR),
            "target_column": TARGET_COLUMN,
            "random_state": RANDOM_STATE,
        }
