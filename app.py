import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
from preprocess import preprocess_dataframe

st.set_page_config(
    page_title="OptoSense Defect Detection",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle styling for cleaner metric cards and spacing
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.2);
        padding: 0.9rem 1rem;
        border-radius: 0.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

META_PATH = "models/model_meta.joblib"
BINARY_PATH = "models/xgb_binary.ubj"
TYPE_PATH = "models/xgb_type.ubj"


@st.cache_resource
def load_artifacts():
    meta = joblib.load(META_PATH)
    binary_booster = xgb.Booster()
    binary_booster.load_model(BINARY_PATH)
    type_booster = xgb.Booster()
    type_booster.load_model(TYPE_PATH)
    return meta, binary_booster, type_booster


def extract_feature_specs(preprocessor):
    """Inspect the fitted ColumnTransformer to build manual input widgets."""
    num_specs = []
    cat_specs = []

    if not hasattr(preprocessor, "transformers_"):
        return num_specs, cat_specs

    for _, trans, cols in preprocessor.transformers_:
        if trans == "drop" or cols is None:
            continue
        col_list = list(cols) if not isinstance(cols, str) else [cols]

        ohe = None
        imputer = None
        if hasattr(trans, "named_steps"):
            for step in trans.named_steps.values():
                if hasattr(step, "categories_"):
                    ohe = step
                if hasattr(step, "statistics_"):
                    imputer = step
        else:
            if hasattr(trans, "categories_"):
                ohe = trans
            if hasattr(trans, "statistics_"):
                imputer = trans

        if ohe is not None:
            for idx, col in enumerate(col_list):
                options = [str(c) for c in ohe.categories_[idx]]
                cat_specs.append((col, options))
        else:
            stats = getattr(imputer, "statistics_", None)
            for idx, col in enumerate(col_list):
                default_val = 0.0
                if stats is not None and idx < len(stats):
                    try:
                        val = float(stats[idx])
                        if np.isfinite(val):
                            default_val = round(val, 4)
                    except (TypeError, ValueError):
                        default_val = 0.0
                num_specs.append((col, default_val))

    return num_specs, cat_specs


def run_predictions(raw_df, meta, binary_booster, type_booster, threshold, is_manual=False):
    preprocessor = meta["preprocessor"]
    label_encoder = meta["label_encoder"]

    dedup_raw = raw_df.drop_duplicates().reset_index(drop=True)
    unit_ids = (
        dedup_raw["unit_id"].astype(str)
        if "unit_id" in dedup_raw.columns
        else pd.Series(np.arange(len(dedup_raw)), dtype=str)
    )

    if is_manual:
        # Work out the flags and cap from the measurements, same as for a batch file
        df_clean = dedup_raw.copy()
        df_clean["dark_current_nA"] = df_clean["dark_current_nA"].clip(upper=meta["cap"])
        df_clean["high_humidity_flag"] = (df_clean["ambient_humidity_pct"] > meta["humidity_90th"]).astype(int)
        df_clean["high_particle_flag"] = (df_clean["particle_count_per_m3"] > meta["particle_90th"]).astype(int)
        df_clean = df_clean[meta["selected_features"]]
    else:
        df_clean = preprocess_dataframe(dedup_raw, meta=meta)
    X_input = preprocessor.transform(df_clean)

    dmat = xgb.DMatrix(X_input)
    probs = binary_booster.predict(dmat)
    if probs.ndim > 1:
        probs = probs[:, 1]
    preds = (probs >= threshold).astype(int)

    type_raw = type_booster.predict(dmat)
    type_idx = np.argmax(type_raw, axis=1) if type_raw.ndim > 1 else type_raw.astype(int)
    defect_types = label_encoder.inverse_transform(type_idx)

    results = pd.DataFrame(
        {
            "unit_id": unit_ids,
            "defect_probability": np.round(probs, 4),
            "is_defective": preds,
            "status": np.where(preds == 1, "Defective", "Good"),
            "predicted_defect_type": np.where(preds == 1, defect_types, "None"),
        }
    )
    return results


meta, binary_booster, type_booster = load_artifacts()
preprocessor = meta["preprocessor"]
default_threshold = float(meta.get("threshold", 0.5))
label_encoder = meta["label_encoder"]
num_specs, cat_specs = extract_feature_specs(preprocessor)
# The two flags are calculated, so the user is not asked to enter them
manual_num_specs = [x for x in num_specs if x[0] not in ("high_humidity_flag", "high_particle_flag")]

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("OptoSense Controls")
    threshold = st.slider(
        "Defect Decision Threshold",
        min_value=0.05,
        max_value=0.95,
        value=default_threshold,
        step=0.01,
        help="Units with defect probability at or above this value are flagged as Defective.",
    )
    st.divider()
    st.subheader("Model Summary")
    st.write(f"**Numeric features:** {len(num_specs)}")
    st.write(f"**Categorical features:** {len(cat_specs)}")
    st.write(f"**Default threshold:** `{default_threshold:.2f}`")
    if hasattr(label_encoder, "classes_"):
        st.write("**Defect classes:**")
        st.caption(", ".join(str(c) for c in label_encoder.classes_))

# ---------------- Header ----------------
st.title("🔬 OptoSense Optoelectronic Defect Detection")
st.caption("Inspect individual units manually or upload a batch CSV to detect defects and classify defect types.")

tab_manual, tab_batch = st.tabs(["Manual Single-Unit Input", "Batch CSV Upload"])

# ---------------- Tab 1: Manual Input ----------------
with tab_manual:
    st.subheader("Enter Unit Measurements")
    st.caption("Default values are pre-filled from training statistics. Adjust any measurement and click Predict.")

    with st.form("manual_prediction_form"):
        unit_id = st.text_input("Unit ID (optional)", value="UNIT-001")
        user_inputs = {"unit_id": unit_id}

        if cat_specs:
            st.markdown("**Categorical Parameters**")
            cat_cols = st.columns(3)
            for i, (col_name, options) in enumerate(cat_specs):
                with cat_cols[i % 3]:
                    user_inputs[col_name] = st.selectbox(col_name, options=options)

        if manual_num_specs:
            st.markdown("**Numeric Measurements**")
            num_cols = st.columns(3)
            for i, (col_name, default_val) in enumerate(manual_num_specs):
                with num_cols[i % 3]:
                    user_inputs[col_name] = st.number_input(
                        col_name,
                        value=float(default_val),
                        format="%.4f",
                    )

        submitted = st.form_submit_button("Predict Single Unit", type="primary", use_container_width=True)

    if submitted:
        try:
            single_df = pd.DataFrame([user_inputs])
            res = run_predictions(
                single_df, meta, binary_booster, type_booster, threshold, is_manual=True
            ).iloc[0]

            prob_pct = float(res["defect_probability"]) * 100
            is_def = int(res["is_defective"]) == 1

            if is_def:
                st.error(f"**Defective Unit Detected** — Predicted Type: `{res['predicted_defect_type']}`")
            else:
                st.success("**Unit Passed Inspection (Good)** — No defect detected.")

            c1, c2, c3 = st.columns(3)
            c1.metric("Status", res["status"])
            c2.metric("Defect Probability", f"{prob_pct:.2f}%")
            c3.metric("Predicted Defect Type", res["predicted_defect_type"])

            st.progress(min(max(float(res["defect_probability"]), 0.0), 1.0))
        except Exception as e:
            st.error(f"Could not run prediction on manual input: {e}")

# ---------------- Tab 2: Batch CSV Upload ----------------
with tab_batch:
    st.subheader("Upload Batch CSV")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        st.write(f"Loaded **{len(raw_df):,}** rows and **{raw_df.shape[1]}** columns.")

        with st.expander("Preview uploaded data", expanded=False):
            st.dataframe(raw_df.head(10), use_container_width=True)

        if st.button("Run Batch Predictions", type="primary", use_container_width=True):
            try:
                with st.spinner("Running defect detection..."):
                    st.session_state["results"] = run_predictions(
                        raw_df, meta, binary_booster, type_booster, threshold, is_manual=False
                    )
                    st.session_state["results_file"] = uploaded_file.file_id
            except Exception as e:
                st.session_state.pop("results", None)
                st.error(f"Could not process this file: {e}")

        # Results stay on screen when the filter or download button is clicked
        if "results" in st.session_state and st.session_state.get("results_file") == uploaded_file.file_id:
            results_df = st.session_state["results"]
            total_units = len(results_df)
            defective_count = int(results_df["is_defective"].sum())
            good_count = total_units - defective_count
            defect_rate = (defective_count / total_units * 100) if total_units > 0 else 0.0

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Units", f"{total_units:,}")
            m2.metric("Good Units", f"{good_count:,}")
            m3.metric("Defective Units", f"{defective_count:,}")
            m4.metric("Defect Rate", f"{defect_rate:.2f}%")

            if defective_count > 0:
                st.markdown("**Defect Type Breakdown**")
                defect_counts = (
                    results_df.loc[results_df["is_defective"] == 1, "predicted_defect_type"]
                    .value_counts()
                )
                st.bar_chart(defect_counts)

            filter_choice = st.radio(
                "Filter results table",
                ["All", "Defective Only", "Good Only"],
                horizontal=True,
            )
            if filter_choice == "Defective Only":
                display_df = results_df[results_df["is_defective"] == 1]
            elif filter_choice == "Good Only":
                display_df = results_df[results_df["is_defective"] == 0]
            else:
                display_df = results_df

            st.dataframe(display_df, use_container_width=True)

            csv_bytes = results_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Predictions CSV",
                data=csv_bytes,
                file_name="test_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )
