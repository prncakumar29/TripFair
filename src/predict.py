"""
Inference & Production Prediction Pipeline for Phase 4 of the TripFare project.

Provides reusable prediction functions (load_model, preprocess_input, predict_fare)
compatible with production serving and future Streamlit web UI integration.
"""

from pathlib import Path
from typing import Union, Dict, Any, List, Optional, Tuple
import json
import pandas as pd
import numpy as np
import joblib


class FarePredictor:
    """
    Production inference engine for deserializing model artifacts, preprocessing inputs,
    and generating single-sample or batch taxi fare predictions.
    """

    def __init__(self, models_dir: Union[str, Path] = "models") -> None:
        """
        Initializes FarePredictor.

        Args:
            models_dir: Directory containing serialized model artifacts (.pkl/.joblib).
        """
        self.models_dir = Path(models_dir)
        self.model: Optional[Any] = None
        self.feature_columns: Optional[List[str]] = None
        self.metadata: Optional[Dict[str, Any]] = None
        self.is_loaded: bool = False

    def load_artifacts(self) -> None:
        """
        Loads model, feature column schema, and metadata artifacts from disk.
        """
        model_path = self.models_dir / "best_model.pkl"
        feature_path = self.models_dir / "feature_columns.pkl"
        meta_path = self.models_dir / "metadata.json"

        if not model_path.exists():
            raise FileNotFoundError(f"Serialized model artifact not found at: {model_path}")
        if not feature_path.exists():
            raise FileNotFoundError(f"Feature columns schema artifact not found at: {feature_path}")

        self.model = joblib.load(model_path)
        self.feature_columns = joblib.load(feature_path)

        if meta_path.exists():
            with open(meta_path, "r") as f:
                self.metadata = json.load(f)

        self.is_loaded = True

    def preprocess_input(self, input_data: Union[Dict[str, Any], pd.DataFrame]) -> pd.DataFrame:
        """
        Preprocesses raw input features to align with the training matrix feature schema.

        Args:
            input_data: Single record dictionary or pandas DataFrame.

        Returns:
            pd.DataFrame: Aligned numerical feature matrix ready for model predict().
        """
        if not self.is_loaded:
            self.load_artifacts()

        if isinstance(input_data, dict):
            df_raw = pd.DataFrame([input_data])
        else:
            df_raw = input_data.copy()

        # If missing encoded columns, align against training feature_columns schema with 0 fill
        X_aligned = pd.DataFrame(0, index=df_raw.index, columns=self.feature_columns)

        for col in self.feature_columns:
            if col in df_raw.columns:
                X_aligned[col] = df_raw[col]

        return X_aligned

    def predict_fare(self, input_data: Union[Dict[str, Any], pd.DataFrame]) -> Union[float, np.ndarray]:
        """
        Predicts taxi fare amount ($) for single record or batch DataFrame.

        Args:
            input_data: Input dictionary or DataFrame.

        Returns:
            Union[float, np.ndarray]: Predicted fare amount in USD.
        """
        if not self.is_loaded:
            self.load_artifacts()

        X_prep = self.preprocess_input(input_data)
        predictions = self.model.predict(X_prep)

        if isinstance(input_data, dict) or len(predictions) == 1:
            return round(float(predictions[0]), 2)

        return np.round(predictions, 2)


# Standalone function helpers for direct importing
def load_model(models_dir: str = "models") -> FarePredictor:
    """
    Helper function to load and initialize FarePredictor.

    Args:
        models_dir: Path to models directory.

    Returns:
        FarePredictor: Loaded predictor object.
    """
    predictor = FarePredictor(models_dir=models_dir)
    predictor.load_artifacts()
    return predictor


def predict_fare(input_data: Union[Dict[str, Any], pd.DataFrame], models_dir: str = "models") -> Union[float, np.ndarray]:
    """
    Helper function to generate fare prediction directly from raw input.

    Args:
        input_data: Single dictionary or DataFrame.
        models_dir: Artifacts directory path.

    Returns:
        Union[float, np.ndarray]: Predicted fare amount in USD.
    """
    predictor = load_model(models_dir)
    return predictor.predict_fare(input_data)
