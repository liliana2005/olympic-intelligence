
import ast
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neighbors import NearestNeighbors


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data/raw/athletes.csv"
MODEL_PATH = ROOT / "models/knn_similarity.joblib"

FEATURES = ["age", "gender", "height", "weight", "country_code"]

NUMERIC_FEATURES = ["age", "height", "weight"]
CATEGORICAL_FEATURES = ["gender", "country_code"]


def parse_discipline(value):
    """Extract the first discipline from a stringified list."""
    try:
        items = ast.literal_eval(value)
        return items[0] if isinstance(items, list) and items else None
    except (ValueError, SyntaxError, TypeError):
        return None


def load_athletes(data_path=DATA_PATH):
    """Load and prepare Olympic athlete data."""

    df = pd.read_csv(data_path)

    df["sport"] = df["disciplines"].apply(parse_discipline)

    df["birth_date"] = pd.to_datetime(
        df["birth_date"], errors="coerce"
    )

    df["age"] = (
        pd.Timestamp("2024-07-26") - df["birth_date"]
    ).dt.days / 365.25

    df = df[df["function"] == "Athlete"].copy()

    df["height"] = df["height"].replace(0, np.nan)
    df["weight"] = df["weight"].replace(0, np.nan)

    df = df.reset_index(drop=True)

    return df


def build_similarity_preprocessor():
    """Build preprocessing pipeline for athlete similarity."""

    return ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), NUMERIC_FEATURES),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), CATEGORICAL_FEATURES)
    ])


def train_similarity_model():
    """Train and save the KNN athlete similarity model."""

    df = load_athletes()
    data = df[FEATURES].copy()

    preprocessor = build_similarity_preprocessor()
    X = preprocessor.fit_transform(data)

    knn = NearestNeighbors(
        n_neighbors=min(6, len(df)),
        metric="cosine",
        algorithm="brute"
    )

    knn.fit(X)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump({
        "model": knn,
        "preprocessor": preprocessor,
        "features": FEATURES,
        "data": df
    }, MODEL_PATH)

    print("KNN model saved successfully!")
    print(f"Number of athletes: {len(df)}")

    return knn, preprocessor, df


def load_similarity_model(model_path=MODEL_PATH):
    """Load the saved KNN model bundle."""
    return joblib.load(model_path)


def find_similar_athletes(
    age,
    gender,
    height,
    weight,
    country_code,
    n_neighbors=5,
    model_bundle=None
):
    """
    Find athletes similar to a given athlete profile.

    Returns:
        list: Similar athletes with their cosine similarity scores.
    """

    if model_bundle is None:
        model_bundle = load_similarity_model()

    knn = model_bundle["model"]
    preprocessor = model_bundle["preprocessor"]
    df = model_bundle["data"]

    athlete = pd.DataFrame([{
        "age": age,
        "gender": gender,
        "height": height,
        "weight": weight,
        "country_code": country_code
    }], columns=FEATURES)

    X = preprocessor.transform(athlete)

    k = min(n_neighbors, len(df))

    distances, indices = knn.kneighbors(X, n_neighbors=k)

    results = []

    for idx, distance in zip(indices[0], distances[0]):
        athlete_data = df.iloc[idx]

        results.append({
            "name": athlete_data["name"],
            "sport": athlete_data["sport"],
            "country_code": athlete_data["country_code"],
            "similarity": round(
                float((1 - distance) * 100), 2
            )
        })

    return results


if __name__ == "__main__":
    train_similarity_model()

    results = find_similar_athletes(
        age=25,
        gender="Male",
        height=180,
        weight=75,
        country_code="USA"
    )

    print("\n========== SIMILAR ATHLETES ==========")

    for rank, athlete in enumerate(results, 1):
        print(
            f"{rank}. {athlete['name']} | "
            f"Sport: {athlete['sport']} | "
            f"Similarity: {athlete['similarity']}%"
        )
