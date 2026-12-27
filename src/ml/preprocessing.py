
import ast
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/raw/athletes.csv"

FEATURES = ["age", "gender", "height", "weight", "country_code"]

NUMERIC_FEATURES = ["age", "height", "weight"]

CATEGORICAL_FEATURES = ["gender", "country_code"]


def parse_discipline(value):
    """Extract the first discipline from a stringified list."""
    try:
        parsed = ast.literal_eval(value)
        return parsed[0] if isinstance(parsed, list) and parsed else None
    except (ValueError, SyntaxError, TypeError):
        return None


def load_and_prepare_data(data_path=DATA_PATH):
    """Load Olympic athletes and prepare features and target."""

    df = pd.read_csv(data_path)

    df["sport"] = df["disciplines"].apply(parse_discipline)

    df["birth_date"] = pd.to_datetime(
        df["birth_date"], errors="coerce"
    )

    reference_date = pd.Timestamp("2024-07-26")

    df["age"] = (
        reference_date - df["birth_date"]
    ).dt.days / 365.25

    df = df[df["function"] == "Athlete"].copy()

    df["height"] = df["height"].replace(0, np.nan)
    df["weight"] = df["weight"].replace(0, np.nan)

    df = df.dropna(
        subset=["sport", "age", "gender", "country_code"]
    )

    X = df[FEATURES]
    y = df["sport"]

    return X, y


def build_preprocessor():
    """Build the numerical and categorical preprocessing pipeline."""

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])
