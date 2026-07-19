# 🚖 TripFare – Predicting Urban Taxi Fare with Machine Learning

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-1.25+-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📌 Project Overview

**TripFare** is an end-to-end production-grade Machine Learning application engineered to accurately predict urban taxi fares in the Greater NYC Metropolitan area based on trip GPS coordinates, spatial Haversine distances, temporal rush hour metrics, and passenger counts.

The system combines data ingestion, automated feature engineering, outlier filtering, 5-Fold cross-validated hyperparameter tuning, and a production Streamlit web interface for real-time fare estimations.

---

## 🎯 Objectives & Problem Statement

Urban taxi fare estimation relies on multiple non-linear factors beyond simple odometer distance, including traffic congestion during peak commuter rush hours, night surcharges, toll rates, and airport flat-rate structures (JFK/Newark).

The objective of **TripFare** is to:
1. Build a clean, modular Python codebase following industry OOP and PEP8 standards.
2. Engineer spatial (Haversine distance) and temporal features from raw trip timestamps.
3. Train, benchmark, and tune multiple machine learning regression algorithms.
4. Deploy an intuitive, responsive Streamlit web interface with real-time route estimation and visual analytics.

---

## 🛠️ Technology Stack

- **Core & Processing**: Python 3.11+, Pandas, NumPy, SciPy
- **Visualization**: Matplotlib, Seaborn
- **Machine Learning**: Scikit-Learn (HistGradientBoostingRegressor, RandomForestRegressor), Joblib
- **Web Application**: Streamlit
- **Quality & Versioning**: Git, Pytest, PEP8 standards

---

## 📂 Project Folder Structure

```text
TripFare/
│
├── data/
│   ├── raw/                  # Raw dataset (taxi_fare.csv)
│   ├── processed/            # Cleaned & featured datasets (clean_taxi_fare.csv, featured_taxi_fare.csv, model_ready_data.csv)
│   └── sample/               # Test sample datasets
│
├── notebooks/
│   └── TripFare.ipynb        # Complete end-to-end Jupyter Notebook (Phases 1-5)
│
├── src/                      # Modular Python Package
│   ├── __init__.py           # Package initializer
│   ├── config.py             # Global paths & configuration parameters
│   ├── utils.py              # I/O helpers, logging setup, seed initialization
│   ├── preprocessing.py      # DataPreprocessor (cleaning, datatypes, missing values)
│   ├── feature_engineering.py# FeatureEngineer (Haversine distance, temporal metrics)
│   ├── eda.py                # EDAAnalyzer (summary stats, correlation, demand breakdown)
│   ├── transformation.py     # DataTransformer (outlier filtering, log transform, encoding)
│   ├── feature_selection.py  # FeatureSelector (correlation, Random Forest importance)
│   ├── train.py              # ModelTrainer (regressors training & RandomizedSearchCV tuning)
│   ├── evaluate.py           # ModelEvaluator (R2, MAE, MSE, RMSE, comparison table)
│   ├── predict.py            # FarePredictor (production inference engine)
│   └── visualization.py      # Visualizer (distribution plots, heatmaps, residual charts)
│
├── models/                   # Serialized Production Artifacts
│   ├── best_model.pkl        # Tuned Gradient Boosting model binary
│   ├── preprocessor.pkl      # Preprocessor pipeline artifact
│   ├── feature_columns.pkl   # 32-column feature schema list
│   └── metadata.json         # Deployment metadata & version tracking
│
├── reports/
│   ├── figures/              # Exported plots (distribution, correlation, residuals)
│   └── outputs/              # Model comparison report CSV
│
├── streamlit_app/            # Streamlit Web Application
│   ├── app.py                # Main Streamlit application entry point
│   ├── utils/
│   │   ├── __init__.py
│   │   └── ui_helpers.py     # UI styling, cached model loaders, input encoders
│   └── assets/               # CSS & static assets
│
├── tests/                    # Unit & integration test suite
│
├── requirements.txt          # Production dependencies
├── README.md                 # Project documentation
├── .gitignore                # Version control ignore rules
├── LICENSE                   # MIT License
└── main.py                   # Complete pipeline execution script
```

---

## 🏆 Model Benchmark & Performance

Evaluated on 20% unseen test set (`41,828` records):

| Rank | Model Name | 5-Fold CV $R^2$ | Test $R^2$ Score | Test MAE ($) | Test RMSE ($) | Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 🥇 **1** | **Gradient Boosting (Tuned)** | **0.9582** | **0.9556** | **$1.00** | **$2.75** | **Production Winner** |
| 🥈 **2** | **Random Forest Regressor** | `N/A` | `0.9529` | `$1.02` | `$2.83` | Baseline Ensemble |
| 🥉 **3** | **Linear Regression** | `N/A` | `0.9045` | `$1.79` | `$4.03` | Linear Baseline |
| **4** | **Ridge Regression** | `N/A` | `0.9045` | `$1.79` | `$4.03` | L2 Regularized |
| **5** | **Lasso Regression** | `N/A` | `0.8625` | `$1.89` | `$4.84` | L1 Regularized |

---

## 💻 Installation Steps

1. **Clone Repository**:
   ```bash
   git clone https://github.com/your-username/TripFare.git
   cd TripFare
   ```

2. **Create Virtual Environment**:
   ```bash
   python -m venv .venv
   ```

3. **Activate Environment**:
   - **Windows**:
     ```bash
     .venv\Scripts\activate
     ```
   - **macOS / Linux**:
     ```bash
     source .venv/bin/activate
     ```

4. **Install Dependencies**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## 🚀 How to Run

### 1. Run Complete Machine Learning Pipeline (Phases 1-4)
```bash
python main.py
```

### 2. Launch Streamlit Web Application (Phase 5 UI)
```bash
streamlit run streamlit_app/app.py
```

---

## 🔄 End-to-End Workflow Roadmap

- **Phase 1: Ingestion & Cleaning**: Converted ISO datetimes, checked nulls/duplicates, removed inverted timestamp anomalies.
- **Phase 2: Feature Engineering & EDA**: Calculated Haversine distances, rush hour flags, night surcharges, and airport flat-rate indicators.
- **Phase 3: Transformation & Model Benchmark**: Filtered coordinate & fare outliers, log-transformed skewed features, One-Hot encoded categoricals, trained 5 regression baselines.
- **Phase 4: Optimization & Pipeline**: Conducted 5-Fold RandomizedSearchCV hyperparameter tuning on Gradient Boosting, generated diagnostic plots, and serialized production artifacts (`models/`).
- **Phase 5: Streamlit Web UI**: Built multi-page interactive web application with cached model inference, real-time input validation, and route visualization.

---

## 📜 License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.
