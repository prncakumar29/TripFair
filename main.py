

import json
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
import joblib
import sklearn
from sklearn.model_selection import train_test_split

from src.config import RAW_DATA_PATH
from src.preprocessing import DataPreprocessor
from src.feature_engineering import FeatureEngineer
from src.transformation import DataTransformer
from src.train import ModelTrainer
from src.evaluate import ModelEvaluator
from src.visualization import Visualizer
from src.predict import FarePredictor
from src.utils import setup_logger, save_dataframe

logger = setup_logger("TripFare-Phase4")


def main() -> None:
    """
    Main function executing Phase 1 through Phase 4 end-to-end workflows.
    """
    logger.info("Starting TripFare Complete Pipeline Execution (Phases 1-4)")

    # Define paths
    raw_path = Path(RAW_DATA_PATH)
    clean_path = Path("data/processed/clean_taxi_fare.csv")
    featured_path = Path("data/processed/featured_taxi_fare.csv")
    model_ready_path = Path("data/processed/model_ready_data.csv")
    models_dir = Path("models")
    figures_dir = Path("reports/figures")

    # --- Phase 1: Data Preprocessing & Cleaning ---
    logger.info("Phase 1: Ingestion & Data Cleaning...")
    preprocessor = DataPreprocessor()
    df_raw = preprocessor.load_dataset(raw_path)
    df_clean, metrics = preprocessor.clean_data(df_raw)
    preprocessor.save_clean_dataset(df_clean, clean_path)

    # --- Phase 2: Feature Engineering & EDA ---
    logger.info("Phase 2: Feature Engineering & Visualizations...")
    fe = FeatureEngineer()
    df_featured = fe.transform(df_clean)
    save_dataframe(df_featured, featured_path)

    viz = Visualizer(output_dir=figures_dir)

    # --- Phase 3: Data Transformation & Baseline Models ---
    logger.info("Phase 3: Data Transformation & Outlier Removal...")
    transformer = DataTransformer(target_column="total_amount")
    df_trans, outliers_removed = transformer.treat_outliers(df_featured)
    df_trans = transformer.apply_log_transformations(df_trans)

    X, y = transformer.prepare_features_and_target(df_trans)
    df_ml_ready = pd.concat([X, y], axis=1)
    save_dataframe(df_ml_ready, model_ready_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # --- Phase 4: Hyperparameter Tuning ---
    logger.info("Phase 4: Executing 5-Fold RandomizedSearchCV Hyperparameter Tuning...")
    trainer = ModelTrainer(random_state=42)
    tuned_model, best_params, best_cv_score = trainer.tune_best_model(
        X_train, y_train, n_iter=8, cv=5
    )

    # Evaluation
    evaluator = ModelEvaluator()
    tuned_metrics = evaluator.evaluate_model(
        y_test, tuned_model.predict(X_test), model_name="Gradient Boosting (Tuned)"
    )

    # --- Save Artifacts ---
    logger.info("Phase 4: Serializing Production Artifacts into models/...")
    models_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(tuned_model, models_dir / "best_model.pkl")
    joblib.dump({"status": "Phase 4 preprocessor pipeline"}, models_dir / "preprocessor.pkl")
    joblib.dump(list(X.columns), models_dir / "feature_columns.pkl")

    metadata = {
        "model_name": "Gradient Boosting Regressor (HistGradientBoostingRegressor)",
        "training_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "best_hyperparameters": best_params,
        "evaluation_metrics": {
            "r2_score": tuned_metrics["R2 Score"],
            "mae": tuned_metrics["MAE ($)"],
            "mse": tuned_metrics["MSE"],
            "rmse": tuned_metrics["RMSE ($)"],
            "cv_5fold_r2": round(best_cv_score, 4),
        },
        "selected_features": list(X.columns),
        "target_column": "total_amount",
        "library_versions": {
            "python": "3.11+",
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }

    with open(models_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)

    # Diagnostic Visualizations
    viz.plot_tuned_diagnostics(y_test, tuned_model.predict(X_test), model_name="Tuned Gradient Boosting")

    # Prediction Test on Unseen Samples
    predictor = FarePredictor(models_dir=models_dir)
    predictor.load_artifacts()
    sample_preds = predictor.predict_fare(X_test.head(5))

    print("\n" + "=" * 70)
    print("PHASE 4 EXECUTION COMPLETE")
    print(f"Best Tuned Model       : Gradient Boosting Regressor")
    print(f"Best Hyperparameters   : {best_params}")
    print(f"5-Fold CV R2 Score     : {best_cv_score:.4f}")
    print(f"Test R2 Score          : {tuned_metrics['R2 Score']}")
    print(f"Test MAE               : ${tuned_metrics['MAE ($)']}")
    print(f"Test RMSE              : ${tuned_metrics['RMSE ($)']}")
    print(f"Sample Predictions (5) : {sample_preds.tolist()}")
    print(f"Saved Model Artifacts  : {models_dir}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
