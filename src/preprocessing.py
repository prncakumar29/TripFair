"""
Data Preprocessing & Quality Assessment module for Phase 1.

Provides modular functions and classes for raw dataset ingestion, dataset overview generation,
data quality assessment, data type validation, safe data cleaning, and dataset exporting.
"""

from pathlib import Path
from typing import Dict, Any, Tuple, Union
import pandas as pd
import numpy as np


class DataPreprocessor:
    """
    Data preprocessor responsible for Phase 1 data ingestion, quality audits,
    data type conversions, and safe cleaning of taxi fare datasets.
    """

    def __init__(self) -> None:
        """Initializes the DataPreprocessor."""
        pass

    def load_dataset(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """
        Loads dataset from CSV file path with error handling.

        Args:
            file_path: Path to the raw CSV dataset.

        Returns:
            pd.DataFrame: Loaded raw dataset.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Raw dataset file not found at: {path}")

        df = pd.read_csv(path)
        return df

    def get_dataset_overview(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generates a comprehensive dataset overview summary dictionary.

        Args:
            df: Input DataFrame.

        Returns:
            Dict[str, Any]: Dataset metrics including shape, columns, dtypes, and memory usage.
        """
        memory_usage_mb = round(df.memory_usage(deep=True).sum() / (1024 ** 2), 2)
        return {
            "shape": df.shape,
            "num_rows": df.shape[0],
            "num_columns": df.shape[1],
            "column_names": df.columns.tolist(),
            "data_types": df.dtypes.to_dict(),
            "memory_usage_mb": memory_usage_mb,
            "statistical_summary": df.describe(),
        }

    def get_data_quality_report(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generates a detailed data quality assessment report table.

        Args:
            df: Input DataFrame.

        Returns:
            pd.DataFrame: Data quality metrics per column (null count, null %, data type, unique count).
        """
        null_counts = df.isnull().sum()
        null_percentages = round((null_counts / len(df)) * 100, 4)
        dtypes = df.dtypes
        unique_counts = df.nunique()

        quality_report = pd.DataFrame(
            {
                "Data Type": dtypes,
                "Missing Values": null_counts,
                "Null Percentage (%)": null_percentages,
                "Unique Values": unique_counts,
            }
        )
        return quality_report

    def check_duplicates_and_invalids(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Checks for duplicate rows, duplicate columns, empty string fields, and datetime anomalies.

        Args:
            df: Input DataFrame.

        Returns:
            Dict[str, Any]: Dictionary summarizing duplicates and data anomaly counts.
        """
        duplicate_rows = int(df.duplicated().sum())
        duplicate_cols = df.columns[df.columns.duplicated()].tolist()

        # Check for empty strings in object/string columns
        empty_string_counts = {}
        for col in df.select_dtypes(include=["object", "string"]).columns:
            empty_count = int((df[col].astype(str).str.strip() == "").sum())
            empty_string_counts[col] = empty_count

        return {
            "duplicate_rows": duplicate_rows,
            "duplicate_columns": duplicate_cols,
            "empty_string_counts": empty_string_counts,
        }

    def convert_datatypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Converts datetime string columns to pandas Datetime format and validates column types.

        Args:
            df: Input DataFrame.

        Returns:
            pd.DataFrame: DataFrame with corrected datatypes.
        """
        df_converted = df.copy()

        # Convert pickup and dropoff datetimes if present
        if "tpep_pickup_datetime" in df_converted.columns:
            df_converted["tpep_pickup_datetime"] = pd.to_datetime(
                df_converted["tpep_pickup_datetime"], errors="coerce"
            )

        if "tpep_dropoff_datetime" in df_converted.columns:
            df_converted["tpep_dropoff_datetime"] = pd.to_datetime(
                df_converted["tpep_dropoff_datetime"], errors="coerce"
            )

        return df_converted

    def clean_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Performs safe data cleaning:
        - Removes duplicate rows
        - Converts datetime datatypes
        - Removes obviously invalid records (e.g. dropoff before pickup, null datetimes)

        Args:
            df: Raw DataFrame.

        Returns:
            Tuple[pd.DataFrame, Dict[str, Any]]: Cleaned DataFrame and cleaning metadata metrics.
        """
        initial_rows = len(df)

        # 1. Remove duplicate rows
        df_clean = df.drop_duplicates().copy()
        duplicates_removed = initial_rows - len(df_clean)

        # 2. Fix datatypes
        df_clean = self.convert_datatypes(df_clean)

        # 3. Handle null datetimes if any
        datetime_null_mask = (
            df_clean["tpep_pickup_datetime"].isnull()
            | df_clean["tpep_dropoff_datetime"].isnull()
        )
        null_datetime_rows = int(datetime_null_mask.sum())
        df_clean = df_clean[~datetime_null_mask].copy()

        # 4. Remove impossible records (dropoff datetime prior to pickup datetime)
        invalid_time_mask = (
            df_clean["tpep_dropoff_datetime"] < df_clean["tpep_pickup_datetime"]
        )
        invalid_time_rows = int(invalid_time_mask.sum())
        df_clean = df_clean[~invalid_time_mask].copy()

        total_rows_removed = initial_rows - len(df_clean)

        metrics = {
            "initial_rows": initial_rows,
            "final_rows": len(df_clean),
            "duplicates_removed": duplicates_removed,
            "null_datetime_rows_removed": null_datetime_rows,
            "invalid_time_rows_removed": invalid_time_rows,
            "total_rows_removed": total_rows_removed,
        }

        return df_clean, metrics

    def save_clean_dataset(
        self, df: pd.DataFrame, output_path: Union[str, Path]
    ) -> Path:
        """
        Saves cleaned DataFrame to processed CSV destination.

        Args:
            df: Cleaned DataFrame.
            output_path: Path destination to save CSV.

        Returns:
            Path: Path object where dataset was saved.
        """
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(destination, index=False)
        return destination
