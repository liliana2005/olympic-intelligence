
import ast
import joblib
import numpy as np
import pandas as pd
from functools import lru_cache
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data/raw/athletes.csv"
MODEL_PATH = ROOT / "models/knn_similarity.joblib"

FEATURES = ["age", "height"]


def parse_discipline(value):
    try:
        items = ast.literal_eval(value)
        return items[0] if isinstance(items, list) and items else "Unknown"
    except (ValueError, SyntaxError, TypeError):
        return "Unknown"


def load_athletes():
    df = pd.read_csv(DATA_PATH)

    df["sport"] = df["disciplines"].apply(parse_discipline)
    df["birth_date"] = pd.to_datetime(df["birth_date"], errors="coerce")
    df["age"] = (
        pd.Timestamp("2024-07-26") - df["birth_date"]
    ).dt.days / 365.25

    df = df[df["function"] == "Athlete"].copy()
    df["height"] = df["height"].replace(0, np.nan)
    df["weight"] = df["weight"].replace(0, np.nan)

    df = df.dropna(subset=["age", "gender"])
    df = df.drop_duplicates(subset=["name", "gender", "birth_date"])
    df = df.reset_index(drop=True)

    return df


def build_similarity_preprocessor():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])


def train_similarity_model():
    df = load_athletes()

    models = {}

    for gender in ["Female", "Male"]:
        subset = df[df["gender"] == gender].copy()

        preprocessor = build_similarity_preprocessor()
        X = preprocessor.fit_transform(subset[FEATURES])

        knn = NearestNeighbors(
            metric="euclidean",
            algorithm="brute",
        )
        knn.fit(X)

        models[gender] = {
            "model": knn,
            "preprocessor": preprocessor,
            "data": subset,
        }

    joblib.dump(models, MODEL_PATH)
    print("KNN models saved successfully!")

    return models


@lru_cache(maxsize=1)
def load_similarity_models():
    if not MODEL_PATH.exists():
        train_similarity_model()

    return joblib.load(MODEL_PATH)

def find_similar_athletes(
    age,
    gender,
    height,
    weight=None,
    country_code=None,
    n_neighbors=5,
):
    models = load_similarity_models()

    if gender not in models:
        raise ValueError("Gender must be Female or Male.")

    bundle = models[gender]
    df = bundle["data"]
    knn = bundle["model"]
    preprocessor = bundle["preprocessor"]

    profile = pd.DataFrame([{
        "age": age,
        "height": height,
    }], columns=FEATURES)

    X = preprocessor.transform(profile)

    k = min(n_neighbors, len(df))
    distances, indices = knn.kneighbors(X, n_neighbors=k)

    results = []

    for idx, distance in zip(indices[0], distances[0]):
        athlete = df.iloc[idx]

        results.append({
            "name": athlete["name"],
            "sport": athlete["sport"],
            "country_code": athlete["country_code"],
            "age": round(float(athlete["age"]), 1),
            "gender": athlete["gender"],
            "height": athlete["height"],
            "weight": athlete["weight"],
            "distance": round(float(distance), 4),
        })

    return results


if __name__ == "__main__":
    train_similarity_model()
