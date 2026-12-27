
import ast
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/athletes.csv"

df = pd.read_csv(DATA)

def get_sport(value):
    try:
        items = ast.literal_eval(value)
        return items[0] if items else None
    except:
        return None

df["sport"] = df["disciplines"].apply(get_sport)
df["birth_date"] = pd.to_datetime(df["birth_date"], errors="coerce")
df["age"] = (pd.Timestamp("2024-07-26") - df["birth_date"]).dt.days / 365.25

df = df[df["function"] == "Athlete"].copy()
df["height"] = df["height"].replace(0, np.nan)
df["weight"] = df["weight"].replace(0, np.nan)

features = ["age", "gender", "height", "weight", "country_code"]
data = df[features].copy()

numeric = ["age", "height", "weight"]
categorical = ["gender", "country_code"]

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

X = preprocessor.fit_transform(data)

knn = NearestNeighbors(n_neighbors=6, metric="cosine", algorithm="brute")
knn.fit(X)
joblib.dump(
    {"model": knn, "preprocessor": preprocessor, "features": features, "data": df},
    ROOT / "models/knn_similarity.joblib"
)

print("KNN model saved successfully!")


distances, indices = knn.kneighbors(X[:1])

print("\n========== KNN SIMILAR ATHLETES ==========")
for rank, (idx, distance) in enumerate(zip(indices[0][1:], distances[0][1:]), 1):
    athlete = df.iloc[idx]
    print(
        f"{rank}. {athlete['name']} | "
        f"Sport: {athlete['sport']} | "
        f"Similarity: {(1-distance)*100:.1f}%"
    )

print("\nKNN model trained successfully!")
