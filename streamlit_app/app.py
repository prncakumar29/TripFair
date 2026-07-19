"""
Streamlit Web Application Entry Point for TripFare.

Interactive multi-page web dashboard for urban taxi fare prediction, model analytics,
real-time input predictions, and exploratory data analysis.
"""

import sys
from pathlib import Path

# Ensure project root and streamlit_app directory are in sys.path
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datetime import date, time
import time as time_module
from typing import Any, List, Dict
import pandas as pd
import streamlit as st

# Import UI helpers and inference pipeline
from utils.ui_helpers import (
    load_prediction_artifacts,
    get_system_metrics,
    calculate_haversine_distance,
    validate_user_inputs,
    build_feature_input_matrix,
    load_custom_css,
    fetch_osrm_route,
    build_route_map,
)
from streamlit_folium import st_folium


def render_footer() -> None:
    """Renders global minimal SaaS application footer."""
    st.markdown(
        """
        <div class="footer-container">
            <div class="footer-links">🚖 TripFare — Urban Taxi Fare Prediction System</div>
            
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_home_page(metrics: Dict[str, Any]) -> None:
    """Renders the redesigned SaaS Home dashboard landing page."""
    # Hero Section
    st.markdown(
        """
        <div class="hero-container">
            <div class="hero-title">🚖 TripFare</div>
            <div class="hero-subtitle">AI Powered Urban Taxi Fare Prediction System</div>
            <div class="hero-desc">
                Predict New York City Taxi Fares in real-time using Machine Learning, Spatial Analytics, and Gradient Boosting.
                Trained on high-volume urban trip transactions with automated spatial feature extraction.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


    st.markdown("<div style='margin-bottom: 1.5rem;'></div>", unsafe_allow_html=True)

    # Dashboard Metric Cards
    st.markdown("<div class='section-header'>📊 Model Performance Dashboard</div>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f"""
            <div class="dashboard-card">
                <div class="card-label">Best Model</div>
                <div class="card-value">{metrics['short_model_name']}</div>
                <div class="card-subtext">HistGradientBoostingRegressor</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="dashboard-card">
                <div class="card-label">Prediction Accuracy (R²)</div>
                <div class="card-value">{metrics['r2_percentage']}</div>
                <div class="card-subtext">Test Set R² Score</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""
            <div class="dashboard-card">
                <div class="card-label">Mean Absolute Error (MAE)</div>
                <div class="card-value">{metrics['mae_usd']}</div>
                <div class="card-subtext">Average Error Variance</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='margin-bottom: 1rem;'></div>", unsafe_allow_html=True)

    col4, col5, col6 = st.columns(3)
    with col4:
        st.markdown(
            f"""
            <div class="dashboard-card">
                <div class="card-label">Root Mean Sq. Error (RMSE)</div>
                <div class="card-value">{metrics['rmse_usd']}</div>
                <div class="card-subtext">Standard Error Magnitude</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col5:
        st.markdown(
            f"""
            <div class="dashboard-card">
                <div class="card-label">Dataset Size</div>
                <div class="card-value">{metrics['dataset_size']}</div>
                <div class="card-subtext">NYC Taxi Trips Logged</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col6:
        st.markdown(
            f"""
            <div class="dashboard-card">
                <div class="card-label">Inference Speed</div>
                <div class="card-value">{metrics['inference_time']}</div>
                <div class="card-subtext">Sub-millisecond Latency</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Visual Project Workflow Timeline
    st.markdown("<div class='section-header'>🔄 End-to-End ML Pipeline Architecture</div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="timeline-container">
            <div class="timeline-grid">
                <div class="timeline-node">Dataset Ingestion</div>
                <div class="timeline-arrow">➔</div>
                <div class="timeline-node">Data Cleaning</div>
                <div class="timeline-arrow">➔</div>
                <div class="timeline-node">Feature Engineering</div>
                <div class="timeline-arrow">➔</div>
                <div class="timeline-node">EDA Analytics</div>
                <div class="timeline-arrow">➔</div>
                <div class="timeline-node">Regression Models</div>
                <div class="timeline-arrow">➔</div>
                <div class="timeline-node">Hyperparameter Tuning</div>
                <div class="timeline-arrow">➔</div>
                <div class="timeline-node">Real-time Prediction</div>
                <div class="timeline-arrow">➔</div>
                <div class="timeline-node">Streamlit Deployment</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Features Section
    st.markdown("<div class='section-header'>⚡ Platform Features</div>", unsafe_allow_html=True)
    fcol1, fcol2, fcol3 = st.columns(3)

    with fcol1:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-title">📍 GPS Based Prediction</div>
                <div class="feature-desc">Predict fares dynamically using exact pickup and dropoff spatial coordinates.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='margin-bottom: 1rem;'></div>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-title">⚡ Fast Prediction</div>
                <div class="feature-desc">Inference response time under 10 milliseconds optimized for production execution.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with fcol2:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-title">🧠 Machine Learning</div>
                <div class="feature-desc">Tuned Gradient Boosting Regressor achieving 95.56% R² accuracy.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='margin-bottom: 1rem;'></div>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-title">🌎 Spatial Analytics</div>
                <div class="feature-desc">Real-time Haversine distance calculation and route mapping visualization.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with fcol3:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-title">📊 Feature Engineering</div>
                <div class="feature-desc">32 engineered features derived from temporal, spatial, and ratecode signals.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='margin-bottom: 1rem;'></div>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-title">✔ Production Ready</div>
                <div class="feature-desc">Cached inference artifacts, modular pipeline architecture, and light footprint.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Why TripFare Section
    st.markdown("<div class='section-header'>🌟 Why TripFare Architecture</div>", unsafe_allow_html=True)
    wcol1, wcol2, wcol3 = st.columns(3)
    with wcol1:
        st.markdown('<div class="why-card">✔ End-to-End ML Pipeline</div>', unsafe_allow_html=True)
        st.markdown("<div style='margin-bottom: 0.5rem;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="why-card">✔ Streamlit Dashboard</div>', unsafe_allow_html=True)
    with wcol2:
        st.markdown('<div class="why-card">✔ Hyperparameter Tuned</div>', unsafe_allow_html=True)
        st.markdown("<div style='margin-bottom: 0.5rem;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="why-card">✔ Interactive Route Maps</div>', unsafe_allow_html=True)
    with wcol3:
        st.markdown('<div class="why-card">✔ Production Ready</div>', unsafe_allow_html=True)
        st.markdown("<div style='margin-bottom: 0.5rem;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="why-card">✔ Portfolio & GitHub Ready</div>', unsafe_allow_html=True)

    render_footer()


def render_prediction_page(model: Any, feature_columns: list, metrics: Dict[str, Any]) -> None:
    """Renders the Fare Prediction page with interactive 4-card layout and dynamic fare result."""
    st.markdown("<h2 style='font-weight: 800; color: #0f172a; margin-bottom: 0.2rem;'>🔮 Predict Taxi Fare</h2>", unsafe_allow_html=True)
    st.markdown("Enter trip parameters into the cards below to calculate the estimated New York City taxi fare in real-time.")

    st.markdown("<div style='margin-bottom: 1.25rem;'></div>", unsafe_allow_html=True)

    with st.form("fare_prediction_form"):
        # Row 1: Card 1 (Pickup Details) & Card 2 (Dropoff Details)
        r1_c1, r1_c2 = st.columns(2)

        with r1_c1:
            with st.container(border=True):
                st.markdown('<div class="card-header-title">📍 Pickup Details</div>', unsafe_allow_html=True)
                pickup_lat = st.number_input(
                    "Pickup Latitude",
                    min_value=40.4000,
                    max_value=41.2000,
                    value=40.7589,
                    step=0.0050,
                    format="%.4f",
                    help="Times Square default: 40.7589",
                )
                pickup_lon = st.number_input(
                    "Pickup Longitude",
                    min_value=-74.5000,
                    max_value=-73.5000,
                    value=-73.9851,
                    step=0.0050,
                    format="%.4f",
                    help="Times Square default: -73.9851",
                )

        with r1_c2:
            with st.container(border=True):
                st.markdown('<div class="card-header-title">🏁 Dropoff Details</div>', unsafe_allow_html=True)
                dropoff_lat = st.number_input(
                    "Dropoff Latitude",
                    min_value=40.4000,
                    max_value=41.2000,
                    value=40.6413,
                    step=0.0050,
                    format="%.4f",
                    help="JFK Airport default: 40.6413",
                )
                dropoff_lon = st.number_input(
                    "Dropoff Longitude",
                    min_value=-74.5000,
                    max_value=-73.5000,
                    value=-73.7781,
                    step=0.0050,
                    format="%.4f",
                    help="JFK Airport default: -73.7781",
                )

        st.markdown("<div style='margin-bottom: 0.5rem;'></div>", unsafe_allow_html=True)

        # Row 2: Card 3 (Pickup Information) & Card 4 (Ride Information)
        r2_c1, r2_c2 = st.columns(2)

        with r2_c1:
            with st.container(border=True):
                st.markdown('<div class="card-header-title">🕒 Pickup Information</div>', unsafe_allow_html=True)
                pickup_date_input = st.date_input("Pickup Date", value=date.today())
                pickup_time_input = st.time_input("Pickup Time", value=time(17, 30))

        with r2_c2:
            with st.container(border=True):
                st.markdown('<div class="card-header-title">🚕 Ride Information</div>', unsafe_allow_html=True)
                passenger_count = st.number_input(
                    "Passenger Count",
                    min_value=1,
                    max_value=6,
                    value=1,
                    step=1,
                    help="Number of passengers riding (1 to 6)",
                )
                payment_type = st.selectbox(
                    "Payment Type",
                    options=[1, 2, 3, 4],
                    format_func=lambda x: {1: "1 - Credit Card", 2: "2 - Cash", 3: "3 - No Charge", 4: "4 - Dispute"}[x],
                )
                rate_code = st.selectbox(
                    "Rate Code",
                    options=[1, 2, 3, 4, 5, 6],
                    format_func=lambda x: {
                        1: "1 - Standard Rate",
                        2: "2 - JFK Airport Flat",
                        3: "3 - Newark",
                        4: "4 - Nassau/Westchester",
                        5: "5 - Negotiated",
                        6: "6 - Group Ride",
                    }[x],
                )
                store_fwd = st.selectbox(
                    "Store & Forward Flag",
                    options=["N", "Y"],
                    format_func=lambda x: "N - No (Standard)" if x == "N" else "Y - Yes (Offline)",
                )

        st.markdown("<div style='margin-top: 1rem;'></div>", unsafe_allow_html=True)
        submit_btn = st.form_submit_button("🚖 Predict Taxi Fare", type="primary")

    if submit_btn:
        is_valid, err_msg = validate_user_inputs(
            pickup_lat, pickup_lon, dropoff_lat, dropoff_lon, int(passenger_count)
        )

        if not is_valid:
            st.error(f"❌ Input Validation Error: {err_msg}")
        else:
            start_t = time_module.time()

            X_input = build_feature_input_matrix(
                pickup_lat,
                pickup_lon,
                dropoff_lat,
                dropoff_lon,
                int(passenger_count),
                pickup_date_input,
                pickup_time_input,
                payment_type,
                rate_code,
                store_fwd,
                feature_columns,
            )

            predicted_fare = model.predict(X_input)[0]
            exec_time_ms = round((time_module.time() - start_t) * 1000, 2)

            dist_km = calculate_haversine_distance(pickup_lat, pickup_lon, dropoff_lat, dropoff_lon)
            dist_miles = dist_km * 0.621371
            est_duration_min = round((dist_km / 25.0) * 60.0, 1)

            payment_name_map = {1: "Credit Card", 2: "Cash", 3: "No Charge", 4: "Dispute"}

            # Premium Success Card
            st.markdown(
                f"""
                <div class="fare-success-card">
                    <div class="fare-header">🚖 Estimated Taxi Fare</div>
                    <div class="fare-amount">${predicted_fare:.2f} USD</div>
                    <div class="fare-currency-tag">Dataset Currency: United States Dollar (USD) &nbsp;•&nbsp; Inference Latency: {exec_time_ms} ms</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric("Haversine Distance", f"{dist_km:.2f} km ({dist_miles:.2f} mi)")
            with m2:
                st.metric("Est. Duration", f"{est_duration_min} min")
            with m3:
                st.metric("Prediction Confidence", f"High (R² {metrics['r2_percentage']})")
            with m4:
                st.metric("Inference Latency", f"{exec_time_ms} ms")

            # Detailed Ride Summary Section
            st.markdown(
                f"""
                <div class="summary-card">
                    <h4 style="margin-top: 0; margin-bottom: 0.5rem; color: #0f172a; font-weight: 700;">📋 Ride Summary</h4>
                    <div class="summary-grid">
                        <div class="summary-item">
                            <div class="summary-item-label">Pickup Coordinates</div>
                            <div class="summary-item-value">{pickup_lat:.4f}, {pickup_lon:.4f}</div>
                        </div>
                        <div class="summary-item">
                            <div class="summary-item-label">Dropoff Coordinates</div>
                            <div class="summary-item-value">{dropoff_lat:.4f}, {dropoff_lon:.4f}</div>
                        </div>
                        <div class="summary-item">
                            <div class="summary-item-label">Passenger Count</div>
                            <div class="summary-item-value">{passenger_count} Passenger(s)</div>
                        </div>
                        <div class="summary-item">
                            <div class="summary-item-label">Payment Type</div>
                            <div class="summary-item-value">{payment_name_map.get(payment_type, str(payment_type))}</div>
                        </div>
                        <div class="summary-item">
                            <div class="summary-item-label">Estimated Distance</div>
                            <div class="summary-item-value">{dist_km:.2f} km ({dist_miles:.2f} mi)</div>
                        </div>
                        <div class="summary-item">
                            <div class="summary-item-label">Estimated Duration</div>
                            <div class="summary-item-value">{est_duration_min} min</div>
                        </div>
                        <div class="summary-item">
                            <div class="summary-item-label">Model Used</div>
                            <div class="summary-item-value">{metrics['short_model_name']}</div>
                        </div>
                        <div class="summary-item">
                            <div class="summary-item-label">Dataset Currency</div>
                            <div class="summary-item-value">USD</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # OSRM Route Fetching with Graceful Fallback
            route_data = fetch_osrm_route(pickup_lat, pickup_lon, dropoff_lat, dropoff_lon)

            if route_data:
                # Route Summary Card
                st.markdown(
                    f"""
                    <div class="summary-card">
                        <h4 style="margin-top: 0; margin-bottom: 0.5rem; color: #0f172a; font-weight: 700;">🗺 Route Summary</h4>
                        <div class="summary-grid">
                            <div class="summary-item">
                                <div class="summary-item-label">Driving Distance</div>
                                <div class="summary-item-value">{route_data['distance_km']} km ({route_data['distance_mi']} mi)</div>
                            </div>
                            <div class="summary-item">
                                <div class="summary-item-label">Estimated Driving Time</div>
                                <div class="summary-item-value">{route_data['duration_min']} Minutes</div>
                            </div>
                            <div class="summary-item">
                                <div class="summary-item-label">Average Speed</div>
                                <div class="summary-item-value">{route_data['avg_speed_kmh']} km/h</div>
                            </div>
                            <div class="summary-item">
                                <div class="summary-item-label">Route Type</div>
                                <div class="summary-item-value">Fastest Driving Route</div>
                            </div>
                            <div class="summary-item">
                                <div class="summary-item-label">Routing Provider</div>
                                <div class="summary-item-value">{route_data['provider']}</div>
                            </div>
                            <div class="summary-item">
                                <div class="summary-item-label">Route Status</div>
                                <div class="summary-item-value" style="color: #16a34a;">✔ Driving Route Generated</div>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.warning("⚠ Unable to generate driving route. Displaying pickup and dropoff markers only.")

            # Interactive Folium Map
            st.markdown("#### 🗺️ Route Map Overview")
            route_map = build_route_map(
                pickup_lat, pickup_lon,
                dropoff_lat, dropoff_lon,
                route_data=route_data,
            )
            st_folium(route_map, use_container_width=True, height=480, returned_objects=[])

    render_footer()


def render_model_info_page(metadata: dict, metrics: Dict[str, Any]) -> None:
    """Renders the Model Information page with dynamically parsed metrics."""
    st.markdown("<h2 style='font-weight: 800; color: #0f172a;'>📊 Model Performance & Metrics</h2>", unsafe_allow_html=True)
    st.markdown(f"Production model evaluation benchmarks loaded dynamically from artifact metadata. Training Date: `{metrics['training_date']}`.")

    st.markdown("---")

    # Dynamic Metric Cards Grid
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Best Model", metrics['short_model_name'])
    with m2:
        st.metric("Test R² Score", metrics['r2_percentage'])
    with m3:
        st.metric("5-Fold CV Score", metrics['cv_r2_percentage'])
    with m4:
        st.metric("MAE ($ USD)", metrics['mae_usd'])

    st.markdown("<div style='margin-bottom: 1rem;'></div>", unsafe_allow_html=True)

    m5, m6, m7, m8 = st.columns(4)
    with m5:
        st.metric("RMSE ($ USD)", metrics['rmse_usd'])
    with m6:
        st.metric("Training Dataset Size", metrics['dataset_size'])
    with m7:
        st.metric("Selected Features", f"{metrics['features_count']} Features")
    with m8:
        st.metric("Target Variable", "total_amount (USD)")

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### ⚙️ Best Hyperparameters")
        best_params = metadata.get("best_hyperparameters", {
            "min_samples_leaf": 50,
            "max_iter": 200,
            "max_depth": 20,
            "learning_rate": 0.1,
            "l2_regularization": 1.0,
        })
        params_df = pd.DataFrame(list(best_params.items()), columns=["Hyperparameter", "Value"])
        st.table(params_df)

    with col2:
        st.markdown("### 📋 Benchmark Model Ranking")
        benchmark_df = pd.DataFrame(
            [
                {"Rank": 1, "Model": "Gradient Boosting (Tuned)", "R² Score": 0.9556, "RMSE ($ USD)": "$2.75 USD", "MAE ($ USD)": "$1.00 USD"},
                {"Rank": 2, "Model": "Random Forest Regressor", "R² Score": 0.9529, "RMSE ($ USD)": "$2.83 USD", "MAE ($ USD)": "$1.02 USD"},
                {"Rank": 3, "Model": "Linear Regression", "R² Score": 0.9045, "RMSE ($ USD)": "$4.03 USD", "MAE ($ USD)": "$1.79 USD"},
                {"Rank": 4, "Model": "Ridge Regression", "R² Score": 0.9045, "RMSE ($ USD)": "$4.03 USD", "MAE ($ USD)": "$1.79 USD"},
                {"Rank": 5, "Model": "Lasso Regression", "R² Score": 0.8625, "RMSE ($ USD)": "$4.84 USD", "MAE ($ USD)": "$1.89 USD"},
            ]
        )
        st.dataframe(benchmark_df, hide_index=True, use_container_width=True)

    st.markdown("---")

    # Feature Importance Chart Display
    fig_importance = Path("reports/figures/feature_importance.png")
    if fig_importance.exists():
        st.markdown("### 🎯 Feature Importance Breakdown")
        st.image(str(fig_importance), caption="Top Feature Importance Scores derived from Gradient Boosting model.", use_container_width=True)

    render_footer()


def render_eda_page() -> None:
    """Renders the Exploratory Data Analysis page using saved figures."""
    st.markdown("<h2 style='font-weight: 800; color: #0f172a;'>📈 Exploratory Data Analysis (EDA)</h2>", unsafe_allow_html=True)
    st.markdown("Visual insights and spatial-temporal patterns discovered during exploratory analysis of urban taxi trips.")

    st.markdown("---")

    figures_dir = Path("reports/figures")

    fig_dist = figures_dir / "dist_target_amount.png"
    fig_heatmap = figures_dir / "correlation_heatmap.png"
    fig_bivariate = figures_dir / "bivariate_analysis.png"
    fig_demand = figures_dir / "demand_analysis.png"

    if fig_dist.exists():
        st.markdown("### 1. Fare Amount Distribution ($ USD)")
        st.image(str(fig_dist), caption="Target Variable Distribution & Boxplot", use_container_width=True)
        st.info("💡 **Observation**: Fare distribution is right-skewed with a median of $9.50 USD and average of $12.67 USD. Long-distance airport trips form a right-skew tail.")

    if fig_heatmap.exists():
        st.markdown("### 2. Feature Correlation Matrix")
        st.image(str(fig_heatmap), caption="Annotated Correlation Heatmap", use_container_width=True)
        st.info("💡 **Observation**: Haversine distance (`trip_distance_km`) exhibits a strong positive correlation ($r > 0.85$) with `total_amount`.")

    if fig_bivariate.exists():
        st.markdown("### 3. Bivariate Feature Relationships")
        st.image(str(fig_bivariate), caption="Bivariate Scatter & Boxplot Grid", use_container_width=True)
        st.info("💡 **Observation**: Airport flat-rate trips (`RatecodeID 2/3`) cluster around $52.00 USD. Rush hour and night rides introduce systematic meter surcharges.")

    if fig_demand.exists():
        st.markdown("### 4. Demand & Peak Hour Patterns")
        st.image(str(fig_demand), caption="Trip Volume Demand Breakdown", use_container_width=True)
        st.info("💡 **Observation**: Demand peaks sharply at 8:00 AM and 6:00 PM during commuter rush hours.")

    render_footer()


def main() -> None:
    """Main Streamlit execution entry point."""
    st.set_page_config(
        page_title="TripFare – Urban Taxi Fare Predictor",
        page_icon="🚖",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    load_custom_css()

    # Load cached model artifacts
    try:
        model, feature_columns, metadata = load_prediction_artifacts(models_dir="models")
        metrics = get_system_metrics(metadata)
    except Exception as e:
        st.error(f"Error loading model artifacts: {e}")
        return

    # Initialize State-based Navigation
    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "🏠 Home"

    # Sidebar Header
    st.sidebar.markdown(
        """
        <div style="font-size: 1.6rem; font-weight: 800; color: #ffffff; margin-bottom: 0.5rem;">
            🚖 TripFare
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Navigation Radio
    st.sidebar.radio(
        "Select Page",
        options=[
            "🏠 Home",
            "🔮 Predict Fare",
            "📊 Model Information",
            "📈 Exploratory Data Analysis",
        ],
        key="current_page",
    )

    st.sidebar.markdown("---")

    # System Status Section in Sidebar
    st.sidebar.markdown(
        f"""
        <div class="sidebar-status-box">
            <div style="font-weight: 700; color: #ffffff; font-size: 0.9rem; margin-bottom: 0.6rem;">
                System Status
            </div>
            <div class="sidebar-status-item">
                <span>Status</span>
                <span style="color: #4ade80;">🟢 Production Ready</span>
            </div>
            <div class="sidebar-status-item">
                <span>Model</span>
                <span>{metrics['short_model_name']}</span>
            </div>
            <div class="sidebar-status-item">
                <span>Accuracy (R²)</span>
                <span>{metrics['r2_percentage']}</span>
            </div>
            <div class="sidebar-status-item">
                <span>Inference</span>
                <span>{metrics['inference_time']}</span>
            </div>
            <div class="sidebar-status-item">
                <span>Dataset</span>
                <span>{metrics['dataset_name']}</span>
            </div>
            <div class="sidebar-status-item">
                <span>Currency</span>
                <span style="color: #facc15;">{metrics['currency']}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    current_page = st.session_state["current_page"]

    if current_page == "🏠 Home":
        render_home_page(metrics)
    elif current_page == "🔮 Predict Fare":
        render_prediction_page(model, feature_columns, metrics)
    elif current_page == "📊 Model Information":
        render_model_info_page(metadata, metrics)
    elif current_page == "📈 Exploratory Data Analysis":
        render_eda_page()


if __name__ == "__main__":
    main()
