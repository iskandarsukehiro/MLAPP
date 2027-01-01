<<<<<<< HEAD
import numpy as np
import pandas as pd


def fix_temp(df):
    mask = df["reflow_peak_temp"] > 300
    df.loc[mask, "reflow_peak_temp"] = (df.loc[mask, "reflow_peak_temp"] - 32) * 5.0 / 9.0
    return df


def to_date(column):
    try:
        return pd.to_datetime(column, format="%Y-%m-%d %H:%M")
    except ValueError:
        return pd.to_datetime(column, format="%d/%m/%Y %H:%M")


def clean_missing_data(df, medians):
    df["operator_id"] = df["operator_id"].fillna("UNKNOWN")
    df["rework_ticket_id"] = df["rework_ticket_id"].fillna("NO_REWORK")
    df["led_die_supplier"] = df["led_die_supplier"].fillna("NOT_APPLICABLE")
    df["detector_die_supplier"] = df["detector_die_supplier"].fillna("NOT_APPLICABLE")

    numeric_cols_to_fill = [
        "ultrasonic_power_mW",
        "cure_temp_C",
        "ambient_humidity_pct",
        "particle_count_per_m3",
        "xray_void_pct",
        "visual_inspection_score",
        "die_attach_temp_C",
    ]
    for col in numeric_cols_to_fill:
        if col in df.columns and col in medians:
            df[col] = df[col].fillna(medians[col])

    return df


def preprocess_dataframe(raw_df, meta=None):
    df = raw_df.drop_duplicates().copy()

    if "reflow_peak_temp" in df.columns:
        df = fix_temp(df)

    if "timestamp" in df.columns:
        df["timestamp"] = to_date(df["timestamp"])
        df["production_hour"] = df["timestamp"].dt.hour

    if "shift" in df.columns:
        df["shift"] = df["shift"].astype(str).str.strip().str.capitalize()

    if "production_line" in df.columns:
        df["production_line"] = (
            df["production_line"]
            .astype(str)
            .str.strip()
            .str.upper()
            .str.replace("LINE ", "L", regex=False)
        )

    if "die_attach_temp_C" in df.columns:
        df["die_attach_temp_C"] = df["die_attach_temp_C"].replace([-999, 999.9, 0], np.nan)

    meta = meta or {}
    cap = meta.get("cap")
    if cap is not None and "dark_current_nA" in df.columns:
        df["dark_current_nA"] = df["dark_current_nA"].clip(upper=cap)

    medians = meta.get("train_medians", {})
    df = clean_missing_data(df, medians)

    humidity_90th = meta.get("humidity_90th")
    if humidity_90th is not None and "ambient_humidity_pct" in df.columns:
        df["high_humidity_flag"] = (df["ambient_humidity_pct"] > humidity_90th).astype(int)

    particle_90th = meta.get("particle_90th")
    if particle_90th is not None and "particle_count_per_m3" in df.columns:
        df["high_particle_flag"] = (df["particle_count_per_m3"] > particle_90th).astype(int)

    selected_features = meta.get("selected_features")
    if selected_features:
        missing = [c for c in selected_features if c not in df.columns]
        if missing:
            raise ValueError(f"Missing engineered columns: {missing}")
        df = df[selected_features].copy()

=======
import numpy as np
import pandas as pd


def fix_temp(df):
    mask = df["reflow_peak_temp"] > 300
    df.loc[mask, "reflow_peak_temp"] = (df.loc[mask, "reflow_peak_temp"] - 32) * 5.0 / 9.0
    return df


def to_date(column):
    try:
        return pd.to_datetime(column, format="%Y-%m-%d %H:%M")
    except ValueError:
        return pd.to_datetime(column, format="%d/%m/%Y %H:%M")


def clean_missing_data(df, medians):
    df["operator_id"] = df["operator_id"].fillna("UNKNOWN")
    df["rework_ticket_id"] = df["rework_ticket_id"].fillna("NO_REWORK")
    df["led_die_supplier"] = df["led_die_supplier"].fillna("NOT_APPLICABLE")
    df["detector_die_supplier"] = df["detector_die_supplier"].fillna("NOT_APPLICABLE")

    numeric_cols_to_fill = [
        "ultrasonic_power_mW",
        "cure_temp_C",
        "ambient_humidity_pct",
        "particle_count_per_m3",
        "xray_void_pct",
        "visual_inspection_score",
        "die_attach_temp_C",
    ]
    for col in numeric_cols_to_fill:
        if col in df.columns and col in medians:
            df[col] = df[col].fillna(medians[col])

    return df


def preprocess_dataframe(raw_df, meta=None):
    df = raw_df.drop_duplicates().copy()

    if "reflow_peak_temp" in df.columns:
        df = fix_temp(df)

    if "timestamp" in df.columns:
        df["timestamp"] = to_date(df["timestamp"])
        df["production_hour"] = df["timestamp"].dt.hour

    if "shift" in df.columns:
        df["shift"] = df["shift"].astype(str).str.strip().str.capitalize()

    if "production_line" in df.columns:
        df["production_line"] = (
            df["production_line"]
            .astype(str)
            .str.strip()
            .str.upper()
            .str.replace("LINE ", "L", regex=False)
        )

    if "die_attach_temp_C" in df.columns:
        df["die_attach_temp_C"] = df["die_attach_temp_C"].replace([-999, 999.9, 0], np.nan)

    meta = meta or {}
    cap = meta.get("cap")
    if cap is not None and "dark_current_nA" in df.columns:
        df["dark_current_nA"] = df["dark_current_nA"].clip(upper=cap)

    medians = meta.get("train_medians", {})
    df = clean_missing_data(df, medians)

    humidity_90th = meta.get("humidity_90th")
    if humidity_90th is not None and "ambient_humidity_pct" in df.columns:
        df["high_humidity_flag"] = (df["ambient_humidity_pct"] > humidity_90th).astype(int)

    particle_90th = meta.get("particle_90th")
    if particle_90th is not None and "particle_count_per_m3" in df.columns:
        df["high_particle_flag"] = (df["particle_count_per_m3"] > particle_90th).astype(int)

    selected_features = meta.get("selected_features")
    if selected_features:
        missing = [c for c in selected_features if c not in df.columns]
        if missing:
            raise ValueError(f"Missing engineered columns: {missing}")
        df = df[selected_features].copy()

>>>>>>> cbf1ec5 (Deploy aligned Streamlit defect detector and XGBoost boosters)
    return df.reset_index(drop=True)