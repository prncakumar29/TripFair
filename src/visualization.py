"""
Visualization module for Phase 2 EDA, Phase 3 Model Evaluation, and Phase 4 Tuned Model Diagnostics.

Generates professional, publication-ready figures for EDA, Feature Importance,
Actual vs. Predicted diagnostic plots, Residual error plots, and Error Distributions.
"""

from pathlib import Path
from typing import Optional, List
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


class Visualizer:
    """
    Class responsible for generating and exporting Phase 2-4 graphical plots.
    """

    def __init__(
        self,
        output_dir: Optional[Path] = None,
        style: str = "whitegrid",
    ) -> None:
        """
        Initializes the Visualizer.

        Args:
            output_dir: Directory where generated plots will be saved.
            style: Seaborn plot style template.
        """
        self.output_dir = output_dir or Path("reports/figures")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        sns.set_theme(style=style, palette="muted")
        plt.rcParams["font.sans-serif"] = "DejaVu Sans"
        plt.rcParams["font.size"] = 10

    def plot_correlation_heatmap(
        self, df: pd.DataFrame, columns: List[str], filename: str = "correlation_heatmap.png"
    ) -> Path:
        """Generates and saves an annotated correlation heatmap."""
        plt.figure(figsize=(12, 10))
        corr_matrix = df[columns].corr()
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

        sns.heatmap(
            corr_matrix,
            mask=mask,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            linewidths=0.5,
            cbar_kws={"shrink": 0.8},
        )
        plt.title("Correlation Matrix Heatmap", fontsize=14, pad=15, fontweight="bold")
        plt.tight_layout()

        save_path = self.output_dir / filename
        plt.savefig(save_path, dpi=300)
        plt.close()
        return save_path

    def plot_target_distribution(
        self, df: pd.DataFrame, target_col: str = "total_amount", filename: str = "dist_target_amount.png"
    ) -> Path:
        """Generates target variable distribution and boxplot."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        fare_sample = df[target_col].clip(0, 100)
        sns.histplot(fare_sample, kde=True, ax=axes[0], color="#2b5c8f", bins=50)
        axes[0].set_title(f"Distribution of {target_col} ($0 - $100)", fontweight="bold")
        axes[0].set_xlabel("Total Fare Amount ($)")
        axes[0].set_ylabel("Frequency")

        sns.boxplot(x=fare_sample, ax=axes[1], color="#e76f51")
        axes[1].set_title(f"Boxplot of {target_col}", fontweight="bold")
        axes[1].set_xlabel("Total Fare Amount ($)")

        plt.tight_layout()
        save_path = self.output_dir / filename
        plt.savefig(save_path, dpi=300)
        plt.close()
        return save_path

    def plot_bivariate_relationships(
        self, df: pd.DataFrame, filename: str = "bivariate_analysis.png"
    ) -> Path:
        """Generates a grid of bivariate relationships."""
        fig, axes = plt.subplots(3, 3, figsize=(16, 14))

        sample = df.sample(min(5000, len(df)), random_state=42)
        sns.scatterplot(data=sample, x="trip_distance_km", y="total_amount", alpha=0.4, ax=axes[0, 0], color="#1d3557")
        axes[0, 0].set_title("Fare vs Distance (km)", fontweight="bold")
        axes[0, 0].set_xlim(0, 40)
        axes[0, 0].set_ylim(0, 150)

        sns.scatterplot(data=sample, x="trip_duration_min", y="total_amount", alpha=0.4, ax=axes[0, 1], color="#457b9d")
        axes[0, 1].set_title("Fare vs Trip Duration (min)", fontweight="bold")
        axes[0, 1].set_xlim(0, 120)
        axes[0, 1].set_ylim(0, 150)

        sns.boxplot(data=df, x="passenger_count", y="total_amount", hue="passenger_count", legend=False, ax=axes[0, 2], palette="Blues")
        axes[0, 2].set_title("Fare vs Passenger Count", fontweight="bold")
        axes[0, 2].set_ylim(0, 80)

        hourly_fare = df.groupby("pickup_hour")["total_amount"].mean().reset_index()
        sns.lineplot(data=hourly_fare, x="pickup_hour", y="total_amount", marker="o", ax=axes[1, 0], color="#e76f51")
        axes[1, 0].set_title("Mean Fare vs Pickup Hour", fontweight="bold")

        days_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        weekday_fare = df.groupby("pickup_day_name")["total_amount"].mean().reindex(days_order).reset_index()
        sns.barplot(data=weekday_fare, x="pickup_day_name", y="total_amount", hue="pickup_day_name", legend=False, ax=axes[1, 1], palette="crest")
        axes[1, 1].set_title("Mean Fare vs Day of Week", fontweight="bold")
        axes[1, 1].tick_params(axis="x", rotation=30)

        monthly_fare = df.groupby("pickup_month")["total_amount"].mean().reset_index()
        sns.barplot(data=monthly_fare, x="pickup_month", y="total_amount", hue="pickup_month", legend=False, ax=axes[1, 2], palette="viridis")
        axes[1, 2].set_title("Mean Fare vs Month", fontweight="bold")

        sns.boxplot(data=df, x="is_night_ride", y="total_amount", hue="is_night_ride", legend=False, ax=axes[2, 0], palette="Set2")
        axes[2, 0].set_title("Fare vs Night Ride (0=Day, 1=Night)", fontweight="bold")
        axes[2, 0].set_ylim(0, 80)

        sns.boxplot(data=df, x="is_rush_hour", y="total_amount", hue="is_rush_hour", legend=False, ax=axes[2, 1], palette="Set1")
        axes[2, 1].set_title("Fare vs Rush Hour (0=Non-Peak, 1=Rush)", fontweight="bold")
        axes[2, 1].set_ylim(0, 80)

        sns.boxplot(data=df, x="RatecodeID", y="total_amount", hue="RatecodeID", legend=False, ax=axes[2, 2], palette="Purples")
        axes[2, 2].set_title("Fare vs RatecodeID", fontweight="bold")
        axes[2, 2].set_ylim(0, 150)

        plt.tight_layout()
        save_path = self.output_dir / filename
        plt.savefig(save_path, dpi=300)
        plt.close()
        return save_path

    def plot_demand_analysis(
        self, df: pd.DataFrame, filename: str = "demand_analysis.png"
    ) -> Path:
        """Generates demand analysis charts."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        sns.countplot(data=df, x="pickup_hour", hue="pickup_hour", legend=False, ax=axes[0, 0], palette="magma")
        axes[0, 0].set_title("Trip Demand by Hour of Day", fontweight="bold")

        days_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        sns.countplot(data=df, x="pickup_day_name", order=days_order, hue="pickup_day_name", legend=False, ax=axes[0, 1], palette="rocket")
        axes[0, 1].set_title("Trip Demand by Day of Week", fontweight="bold")
        axes[0, 1].tick_params(axis="x", rotation=30)

        sns.countplot(data=df, x="pickup_month", hue="pickup_month", legend=False, ax=axes[1, 0], palette="mako")
        axes[1, 0].set_title("Trip Demand by Month", fontweight="bold")

        df_temp = df.copy()
        df_temp["Day Type"] = np.where(df_temp["is_weekend"] == 1, "Weekend", "Weekday")
        sns.countplot(data=df_temp, x="Day Type", hue="Day Type", legend=False, ax=axes[1, 1], palette="Spectral")
        axes[1, 1].set_title("Demand: Weekday vs Weekend", fontweight="bold")

        plt.tight_layout()
        save_path = self.output_dir / filename
        plt.savefig(save_path, dpi=300)
        plt.close()
        return save_path

    def plot_feature_importance(
        self, imp_df: pd.DataFrame, top_n: int = 15, filename: str = "feature_importance.png"
    ) -> Path:
        """Plots horizontal bar chart ranking top N feature importances."""
        plt.figure(figsize=(10, 7))
        top_features = imp_df.head(top_n)

        sns.barplot(
            data=top_features,
            x="Importance_Pct",
            y="Feature",
            hue="Feature",
            legend=False,
            palette="viridis",
        )
        plt.title(f"Top {top_n} Most Important Features (Random Forest)", fontsize=14, fontweight="bold", pad=15)
        plt.xlabel("Relative Importance (%)")
        plt.ylabel("Feature")
        plt.tight_layout()

        save_path = self.output_dir / filename
        plt.savefig(save_path, dpi=300)
        plt.close()
        return save_path

    def plot_actual_vs_predicted(
        self, y_true: pd.Series, y_pred: np.ndarray, model_name: str = "Best Model", filename: str = "best_model_actual_vs_predicted.png"
    ) -> Path:
        """Generates Actual vs. Predicted scatter plot."""
        plt.figure(figsize=(8, 6))

        if len(y_true) > 5000:
            idx = np.random.choice(len(y_true), size=5000, replace=False)
            y_t_sample = y_true.iloc[idx] if isinstance(y_true, pd.Series) else y_true[idx]
            y_p_sample = y_pred[idx]
        else:
            y_t_sample = y_true
            y_p_sample = y_pred

        plt.scatter(y_t_sample, y_p_sample, alpha=0.3, color="#1d3557", edgecolors="none")

        max_val = max(max(y_t_sample), max(y_p_sample))
        plt.plot([0, max_val], [0, max_val], "r--", linewidth=2, label="Ideal 1:1 Line")

        plt.title(f"Actual vs. Predicted Fares ({model_name})", fontsize=14, fontweight="bold")
        plt.xlabel("Actual Fare Total ($)")
        plt.ylabel("Predicted Fare Total ($)")
        plt.legend()
        plt.tight_layout()

        save_path = self.output_dir / filename
        plt.savefig(save_path, dpi=300)
        plt.close()
        return save_path

    def plot_residuals(
        self, y_true: pd.Series, y_pred: np.ndarray, model_name: str = "Best Model", filename: str = "best_model_residuals.png"
    ) -> Path:
        """Generates Residual Error Plot."""
        residuals = y_true - y_pred

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        if len(y_pred) > 5000:
            idx = np.random.choice(len(y_pred), size=5000, replace=False)
            y_p_sample = y_pred[idx]
            res_sample = residuals.iloc[idx] if isinstance(residuals, pd.Series) else residuals[idx]
        else:
            y_p_sample = y_pred
            res_sample = residuals

        axes[0].scatter(y_p_sample, res_sample, alpha=0.3, color="#e76f51", edgecolors="none")
        axes[0].axhline(0, color="black", linestyle="--", linewidth=1.5)
        axes[0].set_title(f"Residuals vs Predicted ({model_name})", fontweight="bold")
        axes[0].set_xlabel("Predicted Fare ($)")
        axes[0].set_ylabel("Residual Error ($)")

        sns.histplot(res_sample, kde=True, ax=axes[1], color="#2b5c8f", bins=40)
        axes[1].axvline(0, color="red", linestyle="--", linewidth=1.5)
        axes[1].set_title("Residual Error Distribution", fontweight="bold")
        axes[1].set_xlabel("Residual Error ($)")

        plt.tight_layout()
        save_path = self.output_dir / filename
        plt.savefig(save_path, dpi=300)
        plt.close()
        return save_path

    def plot_tuned_diagnostics(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray,
        imp_df: Optional[pd.DataFrame] = None,
        model_name: str = "Gradient Boosting (Tuned)",
    ) -> Tuple[Path, Path, Path, Path]:
        """
        Generates 4 mandatory Phase 4 diagnostic charts:
        1. Actual vs Predicted
        2. Residuals Plot
        3. Feature Importance
        4. Error Distribution
        """
        p1 = self.plot_actual_vs_predicted(y_true, y_pred, model_name=model_name, filename="tuned_actual_vs_predicted.png")
        p2 = self.plot_residuals(y_true, y_pred, model_name=model_name, filename="tuned_residuals.png")

        p3 = self.output_dir / "tuned_feature_importance.png"
        if imp_df is not None:
            p3 = self.plot_feature_importance(imp_df, top_n=15, filename="tuned_feature_importance.png")

        # Error distribution standalone
        plt.figure(figsize=(8, 5))
        residuals = y_true - y_pred
        sns.histplot(residuals, kde=True, color="#2a9d8f", bins=50)
        plt.axvline(0, color="red", linestyle="--", linewidth=1.5)
        plt.title(f"Prediction Error Distribution ({model_name})", fontsize=14, fontweight="bold")
        plt.xlabel("Absolute Error ($)")
        plt.ylabel("Frequency")
        plt.tight_layout()

        p4 = self.output_dir / "tuned_error_distribution.png"
        plt.savefig(p4, dpi=300)
        plt.close()

        return p1, p2, p3, p4
