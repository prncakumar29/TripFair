"""
General Utility module for the TripFare project.

Provides helper functions for logging, file I/O operations, random seed initialization,
and serialized model loading/saving using joblib.
"""

import logging
import os
import random
from pathlib import Path
from typing import Any, Union

import joblib
import numpy as np
import pandas as pd


def setup_logger(name: str = "TripFare", level: int = logging.INFO) -> logging.Logger:
    """
    Configures and returns a standard logger instance.

    Args:
        name: Name of the logger.
        level: Logging level (e.g., logging.INFO).

    Returns:
        logging.Logger: Configured logger.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s - %(name)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(level)
    return logger


def set_seed(seed: int = 42) -> None:
    """
    Sets reproducible random seeds across Python, NumPy, and random.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)


def load_dataframe(file_path: Union[str, Path]) -> pd.DataFrame:
    """
    Loads tabular data from CSV into a pandas DataFrame.

    Args:
        file_path: Path to the CSV file.

    Returns:
        pd.DataFrame: Loaded dataset.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {path}")
    # Placeholder: Implementation will be expanded in Phase 1
    return pd.read_csv(path)


def save_dataframe(df: pd.DataFrame, file_path: Union[str, Path]) -> None:
    """
    Saves a pandas DataFrame to CSV format.

    Args:
        df: DataFrame to save.
        file_path: Output destination path.
    """
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def save_artifact(artifact: Any, file_path: Union[str, Path]) -> None:
    """
    Serializes and saves a model/scaler object to disk using joblib.

    Args:
        artifact: Python object to serialize.
        file_path: Destination path.
    """
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)


def load_artifact(file_path: Union[str, Path]) -> Any:
    """
    Loads a serialized artifact from disk using joblib.

    Args:
        file_path: Path to serialized artifact.

    Returns:
        Any: Deserialized object.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Artifact not found at: {path}")
    return joblib.load(path)
