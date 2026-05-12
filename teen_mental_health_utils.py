from pathlib import Path
import re

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = Path(r"c:\Users\soraf\Downloads\archive (4)\Teen_Mental_Health_Dataset.csv")
MODEL_PATH = Path(__file__).resolve().with_name("teen_mental_health_model.pkl")

TARGET_COLUMN = "depression_label"

NUMERIC_FEATURES = [
    "age",
    "daily_social_media_hours",
    "sleep_hours",
    "screen_time_before_sleep",
    "academic_performance",
    "physical_activity",
    "stress_level",
    "anxiety_level",
    "addiction_level",
]

CATEGORICAL_FEATURES = [
    "gender",
    "platform_usage",
    "social_interaction_level",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def normalize_columns(columns):
    normalized = []
    for column in columns:
        clean_column = re.sub(r"[^0-9a-zA-Z]+", "_", column.strip().lower()).strip("_")
        normalized.append(clean_column)
    return normalized


def load_teen_mental_health_data(source=DATA_PATH):
    dataframe = pd.read_csv(source)
    dataframe.columns = normalize_columns(dataframe.columns)
    return clean_teen_mental_health_data(dataframe)


def clean_teen_mental_health_data(dataframe):
    cleaned = dataframe.copy()
    cleaned.columns = normalize_columns(cleaned.columns)
    cleaned = cleaned.drop_duplicates()

    object_columns = cleaned.select_dtypes(include="object").columns
    for column in object_columns:
        cleaned[column] = cleaned[column].astype(str).str.strip()

    for column in NUMERIC_FEATURES + [TARGET_COLUMN]:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned = cleaned.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])
    cleaned = cleaned[cleaned["age"].between(13, 19)]
    cleaned = cleaned[cleaned["daily_social_media_hours"].between(0, 24)]
    cleaned = cleaned[cleaned["sleep_hours"].between(0, 24)]
    cleaned = cleaned[cleaned["screen_time_before_sleep"].between(0, 24)]
    cleaned = cleaned[cleaned["academic_performance"].between(0, 5)]
    cleaned = cleaned[cleaned["physical_activity"].between(0, 5)]
    cleaned = cleaned[cleaned["stress_level"].between(1, 10)]
    cleaned = cleaned[cleaned["anxiety_level"].between(1, 10)]
    cleaned = cleaned[cleaned["addiction_level"].between(1, 10)]
    cleaned = cleaned[cleaned[TARGET_COLUMN].isin([0, 1])]

    return cleaned.reset_index(drop=True)


def build_model_pipeline():
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    try:
        onehot_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        onehot_encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", onehot_encoder),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )

    model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def select_features(dataframe):
    return dataframe[FEATURE_COLUMNS].copy()