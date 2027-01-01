<<<<<<< HEAD
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
from preprocess import preprocess_dataframe

st.set_page_config(page_title="OptoSense Defect Detection", page_icon="🔬", layout="wide")

st.title("OptoSense Optoelectronic Defect Detection")
st.caption("Upload a CSV to predict defective units and download the results.")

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


meta, binary_booster, type_booster = load_artifacts()
preprocessor = meta["preprocessor"]
threshold = float(meta.get("threshold", 0.5))
label_encoder = meta["label_encoder"]

uploaded_file = st.file_uploader("Upload CSV file (e.g., optek_defects_test.csv)", type=["csv"])

if uploaded_file is not None:
    raw_df = pd.read_csv(uploaded_file)
    st.write(f"Loaded **{len(raw_df):,}** rows × **{raw_df.shape[1]}** columns")

    if st.button("Run Predictions", type="primary"):
        dedup_raw = raw_df.drop_duplicates().reset_index(drop=True)
        unit_ids = (
            dedup_raw["unit_id"].astype(str)
            if "unit_id" in dedup_raw.columns
            else pd.Series(np.arange(len(dedup_raw)), dtype=str)
        )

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

        results = pd.DataFrame({
            "unit_id": unit_ids.iloc[: len(preds)].values,
            "defect_probability": np.round(probs, 4),
            "predicted_defective": preds,
            "predicted_defect_type": defect_types,
        })

        total = len(results)
        n_def = int(results["predicted_defective"].sum())
        n_good = total - n_def

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Units", f"{total:,}")
        c2.metric("Predicted Good (0)", f"{n_good:,}")
        c3.metric("Predicted Defective (1)", f"{n_def:,}")

        st.dataframe(results.head(50), use_container_width=True)

        csv_bytes = results.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Predictions CSV",
            data=csv_bytes,
            file_name="test_predictions.csv",
            mime="text/csv",
=======
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
from preprocess import preprocess_dataframe

st.set_page_config(page_title="OptoSense Defect Detection", page_icon="🔬", layout="wide")

st.title("OptoSense Optoelectronic Defect Detection")
st.caption("Upload a CSV to predict defective units and download the results.")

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


meta, binary_booster, type_booster = load_artifacts()
preprocessor = meta["preprocessor"]
threshold = float(meta.get("threshold", 0.5))
label_encoder = meta["label_encoder"]

uploaded_file = st.file_uploader("Upload CSV file (e.g., optek_defects_test.csv)", type=["csv"])

if uploaded_file is not None:
    raw_df = pd.read_csv(uploaded_file)
    st.write(f"Loaded **{len(raw_df):,}** rows × **{raw_df.shape[1]}** columns")

    if st.button("Run Predictions", type="primary"):
        dedup_raw = raw_df.drop_duplicates().reset_index(drop=True)
        unit_ids = (
            dedup_raw["unit_id"].astype(str)
            if "unit_id" in dedup_raw.columns
            else pd.Series(np.arange(len(dedup_raw)), dtype=str)
        )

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

        results = pd.DataFrame({
            "unit_id": unit_ids.iloc[: len(preds)].values,
            "defect_probability": np.round(probs, 4),
            "predicted_defective": preds,
            "predicted_defect_type": defect_types,
        })

        total = len(results)
        n_def = int(results["predicted_defective"].sum())
        n_good = total - n_def

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Units", f"{total:,}")
        c2.metric("Predicted Good (0)", f"{n_good:,}")
        c3.metric("Predicted Defective (1)", f"{n_def:,}")

        st.dataframe(results.head(50), use_container_width=True)

        csv_bytes = results.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Predictions CSV",
            data=csv_bytes,
            file_name="test_predictions.csv",
            mime="text/csv",
>>>>>>> cbf1ec5 (Deploy aligned Streamlit defect detector and XGBoost boosters)
        )