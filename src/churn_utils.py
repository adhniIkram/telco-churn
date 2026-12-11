"""Shared data preparation and pipeline construction for the Telco churn project."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder
from imblearn.pipeline import Pipeline

RANDOM_STATE = 42
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
FIG_DIR = PROJECT_DIR / "figures"
RES_DIR = PROJECT_DIR / "results"
MODEL_DIR = PROJECT_DIR / "models"

TARGET = "Churn"
ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "NumAddOnServices"]
ORDINAL = ["Contract"]
CONTRACT_ORDER = [["Month-to-month", "One year", "Two year"]]
BINARY_CAT = ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
BINARY_NUM = ["SeniorCitizen"]
NOMINAL = ["MultipleLines", "InternetService"] + ADDON_COLS + ["PaymentMethod"]


def prepare_features(df):
    """Row-wise cleaning and feature engineering, shared by training and prediction."""
    df = df.copy()
    # 11 blank TotalCharges belong to tenure-0 customers who have not been billed yet -> 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    # Engineered feature: number of add-on services subscribed (row-wise, so no leakage)
    df["NumAddOnServices"] = (df[ADDON_COLS] == "Yes").sum(axis=1)
    return df


def load_and_prepare(path=DATA_PATH):
    """Load the raw CSV and apply the cleaning decisions from the EDA."""
    df = prepare_features(pd.read_csv(path))
    df = df.drop(columns="customerID")
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def split_data(df, test_size=0.2):
    """Stratified train/test split, identical in every notebook."""
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)


def build_preprocessor(scaler=None):
    """Column-wise encoding. `scaler=None` leaves numeric features unscaled (used for Random Forest)."""
    if scaler is not None:
        ordinal = Pipeline([("ord", OrdinalEncoder(categories=CONTRACT_ORDER)), ("scale", MinMaxScaler())])
    else:
        ordinal = OrdinalEncoder(categories=CONTRACT_ORDER)
    return ColumnTransformer([
        ("num", scaler if scaler is not None else "passthrough", NUMERIC),
        ("ord", ordinal, ORDINAL),
        ("bin", OneHotEncoder(drop="if_binary"), BINARY_CAT),
        ("bin_num", "passthrough", BINARY_NUM),
        ("nom", OneHotEncoder(handle_unknown="ignore"), NOMINAL),
    ])


def make_pipeline(model, scaler=None, sampler="passthrough"):
    """Preprocessing -> optional resampling (training folds only) -> model."""
    return Pipeline([("prep", build_preprocessor(scaler)), ("sampler", sampler), ("model", model)])
