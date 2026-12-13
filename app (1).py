
import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import kurtosis, skew

# --------------------------------
# APPLICATION CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="BearingAI | Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models")

# --------------------------------
# LOAD TRAINED MODELS
# --------------------------------

@st.cache_resource
def load_models():

    rul_model = joblib.load(
        os.path.join(MODEL_PATH, "rul_model.pkl")
    )

    health_model = joblib.load(
        os.path.join(MODEL_PATH, "health_model.pkl")
    )

    feature_cols = joblib.load(
        os.path.join(MODEL_PATH, "feature_columns.pkl")
    )

    return rul_model, health_model, feature_cols


try:
    rul_model, health_model, feature_cols = load_models()
    models_loaded = True

except Exception as e:
    models_loaded = False
    model_error = str(e)


# --------------------------------
# HEADER
# --------------------------------

st.title("⚙️ BearingAI")
st.subheader("Predictive Maintenance & Bearing Health Monitoring")

st.caption(
    "AI-Based Bearing Failure Prediction and "
    "Remaining Useful Life Estimation"
)

st.divider()

st.warning(
    "Academic prototype: Current RUL estimates use an "
    "experiment-end-time proxy, and health categories are "
    "derived from timeline thresholds. They are not verified "
    "real-world failure predictions."
)

# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.title("Navigation")

st.sidebar.info(
    "Upload a NASA IMS vibration recording "
    "to analyse its bearing condition."
)

st.sidebar.markdown("### Project Information")
st.sidebar.write("Dataset: NASA IMS Bearing Dataset")
st.sidebar.write("Experiment: First Experiment")
st.sidebar.write("Sensor Channels: 8")
st.sidebar.write("Model: Random Forest")

uploaded_file = st.sidebar.file_uploader(
    "Upload Vibration Recording",
    help="Upload one timestamped NASA IMS text recording."
)

# --------------------------------
# CHECK MODELS
# --------------------------------

if not models_loaded:

    st.error("Model files could not be loaded.")
    st.code(model_error)
    st.stop()

# --------------------------------
# FEATURE EXTRACTION FUNCTION
# --------------------------------

def extract_features(data):

    result = {}

    # Bearing 3 uses sensor channels 5 and 6
    for channel in [5, 6]:

        signal = data.iloc[:, channel - 1].to_numpy(
            dtype=np.float64
        )

        rms = np.sqrt(np.mean(signal ** 2))

        result[f"CH{channel}_Mean"] = np.mean(signal)

        result[f"CH{channel}_RMS"] = rms

        result[f"CH{channel}_STD"] = np.std(
            signal, ddof=1
        )

        result[f"CH{channel}_Kurtosis"] = kurtosis(
            signal, bias=False
        )

        result[f"CH{channel}_Skewness"] = skew(
            signal, bias=False
        )

        result[f"CH{channel}_PeakToPeak"] = np.ptp(
            signal
        )

        result[f"CH{channel}_CrestFactor"] = (
            np.max(np.abs(signal)) / rms
            if rms > 0 else np.nan
        )

    return pd.DataFrame([result]).reindex(
        columns=feature_cols
    )


# --------------------------------
# MAIN DASHBOARD
# --------------------------------

if uploaded_file is None:

    st.info(
        "Upload a NASA IMS vibration recording from "
        "the left sidebar to begin analysis."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Experiment", "First")
    col2.metric("Sensor Channels", "8")
    col3.metric("Model", "Random Forest")

    st.subheader("System Workflow")

    st.markdown("""
    1. Upload vibration sensor data.
    2. Analyse vibration signals.
    3. Extract statistical features.
    4. Predict bearing health stage.
    5. Estimate time remaining until the experiment endpoint.
    """)

    st.subheader("Project Objective")

    st.write(
        "This application demonstrates an AI-based "
        "predictive maintenance workflow using vibration "
        "data from the NASA IMS Bearing Dataset."
    )

else:

    # --------------------------------
    # READ UPLOADED DATA
    # --------------------------------

    try:

        raw_data = pd.read_csv(
            uploaded_file,
            sep=r"\s+",
            header=None
        )

        raw_data = raw_data.apply(
            pd.to_numeric,
            errors="coerce"
        )

        if raw_data.shape != (20480, 8):
            st.error(
                f"Unexpected file shape: {raw_data.shape}. "
                "Expected 20480 rows and 8 channels."
            )
            st.stop()

        if raw_data.isnull().values.any():
            st.error(
                "The uploaded recording contains missing "
                "or invalid numerical values."
            )
            st.stop()

        if not np.isfinite(raw_data.to_numpy()).all():
            st.error("The recording contains infinite values.")
            st.stop()

        # --------------------------------
        # EXTRACT FEATURES
        # --------------------------------

        input_features = extract_features(raw_data)

        if input_features.isnull().values.any():
            st.error("Feature extraction produced invalid values.")
            st.stop()

        # --------------------------------
        # MODEL PREDICTIONS
        # --------------------------------

        predicted_rul = float(
            rul_model.predict(input_features)[0]
        )

        predicted_health = str(
            health_model.predict(input_features)[0]
        )

        # --------------------------------
        # HEALTH RECOMMENDATION
        # --------------------------------

        recommendations = {
            "Healthy": "Continue routine condition monitoring.",
            "Degrading": "Schedule a bearing inspection.",
            "Near Failure": "Prioritize inspection and maintenance."
        }

        recommendation = recommendations.get(
            predicted_health,
            "Review the recorded sensor data."
        )

        # --------------------------------
        # DASHBOARD TABS
        # --------------------------------

        tab1, tab2, tab3, tab4 = st.tabs([
            "Overview",
            "Signal Analysis",
            "Feature Extraction",
            "Prediction"
        ])

        # --------------------------------
        # TAB 1: OVERVIEW
        # --------------------------------

        with tab1:

            st.subheader("Bearing Health Overview")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Predicted Health Stage",
                predicted_health
            )

            c2.metric(
                "RUL Proxy",
                f"{predicted_rul:.2f} Hours"
            )

            c3.metric(
                "Sensor Channels",
                "8"
            )

            st.caption(
                "RUL proxy = estimated time until the experiment "
                "endpoint, not validated time-to-failure."
            )

            st.write("Uploaded file:", uploaded_file.name)

            st.subheader("Sensor Data Information")

            info = pd.DataFrame({
                "Parameter": [
                    "Number of Readings",
                    "Number of Channels",
                    "Missing Values",
                    "Data Type"
                ],
                "Value": [
                    raw_data.shape[0],
                    raw_data.shape[1],
                    int(raw_data.isnull().sum().sum()),
                    "Numerical"
                ]
            })

            st.dataframe(
                info,
                use_container_width=True,
                hide_index=True
            )

        # --------------------------------
        # TAB 2: SIGNAL ANALYSIS
        # --------------------------------

        with tab2:

            st.subheader("Vibration Signal Analysis")

            st.write(
                "Vibration readings from all eight sensor channels."
            )

            signal_plot = raw_data.iloc[::10].copy()

            signal_plot.columns = [
                f"Channel {i}" for i in range(1, 9)
            ]

            st.line_chart(signal_plot)

            st.subheader("Raw Sensor Data")

            st.dataframe(
                raw_data.head(10),
                use_container_width=True
            )

        # --------------------------------
        # TAB 3: FEATURE EXTRACTION
        # --------------------------------

        with tab3:

            st.subheader("Extracted Vibration Features")

            st.write(
                "Statistical features extracted from "
                "Bearing 3 sensor channels."
            )

            st.dataframe(
                input_features.T.rename(
                    columns={0: "Feature Value"}
                ),
                use_container_width=True
            )

            st.download_button(
                "Download Extracted Features",
                data=input_features.to_csv(
                    index=False
                ),
                file_name="bearing_features.csv",
                mime="text/csv"
            )

        # --------------------------------
        # TAB 4: PREDICTION
        # --------------------------------

        with tab4:

            st.subheader("Bearing Health Prediction")

            st.metric(
                "Predicted Health",
                predicted_health
            )

            st.metric(
                "Estimated Experiment-Endpoint Time",
                f"{predicted_rul:.2f} Hours"
            )

            st.subheader("Maintenance Recommendation")

            if predicted_health == "Healthy":
                st.success(recommendation)

            elif predicted_health == "Degrading":
                st.warning(recommendation)

            else:
                st.error(recommendation)

            st.subheader("Model Information")

            st.write(
                "Available trained health classes:",
                list(health_model.classes_)
            )

            st.caption(
                "Predictions are generated by the saved prototype "
                "models. Their labels and RUL target have not yet "
                "been validated against independently measured "
                "bearing failure times."
            )

    except Exception as e:

        st.error("Unable to process the uploaded recording.")
        st.exception(e)


# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption(
    "BearingAI | Final Year Project | "
    "Predictive Maintenance Using Machine Learning"
)
