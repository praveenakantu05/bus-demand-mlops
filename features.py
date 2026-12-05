"""Task 2: Reusable preprocessing + feature engineering (same code for training & inference)."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_COLS = ["route_id", "hour", "day_of_week", "weather", "local_event_level",
            "prev_trip_passengers", "avg_passengers_7d", "is_festival"]
CAT = ["route_id", "weather"]
NUM = ["hour", "day_of_week", "local_event_level", "prev_trip_passengers", "avg_passengers_7d",
       "is_festival", "is_peak_hour", "is_weekend", "demand_trend", "weighted_hist_demand"]

def validate(df: pd.DataFrame):
    """Input validation used by pipeline and API."""
    if (df["prev_trip_passengers"] < 0).any() or (df["avg_passengers_7d"].dropna() < 0).any():
        raise ValueError("Historical passenger counts cannot be negative")
    if not df["hour"].between(0, 23).all():
        raise ValueError("hour must be 0-23")
    if not df["day_of_week"].between(0, 6).all():
        raise ValueError("day_of_week must be 0-6")
    if not df["route_id"].isin(["R1", "R2", "R3", "R4", "R5"]).all():
        raise ValueError("Unknown route_id")
    return df

def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Engineered features - all known BEFORE departure (no leakage)."""
    df = df.copy()
    df["is_peak_hour"] = df["hour"].isin([7, 8, 9, 17, 18, 19]).astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    avg = df["avg_passengers_7d"].fillna(df["prev_trip_passengers"])
    df["demand_trend"] = (df["prev_trip_passengers"] / (avg + 1)).round(3)         # recent vs weekly
    df["weighted_hist_demand"] = (0.6 * df["prev_trip_passengers"] + 0.4 * avg).round(2)
    return df

def build_preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT)])

def build_feature_store(src, dst):
    """Store engineered features separately (offline feature store as parquet/csv)."""
    df = engineer(validate(pd.read_csv(src)))
    df.insert(0, "trip_id", range(len(df)))
    df.to_csv(dst, index=False)
    return dst
