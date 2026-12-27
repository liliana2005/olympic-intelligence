
import ast
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/athletes.csv"

df = pd.read_csv(DATA)

df = df[df["function"] == "Athlete"].copy()
df["birth_date"] = pd.to_datetime(df["birth_date"], errors="coerce")
df["age"] = (pd.Timestamp("2024-07-26") - df["birth_date"]).dt.days / 365.25
df["height"] = df["height"].replace(0, np.nan)
df["weight"] = df["weight"].replace(0, np.nan)

features = ["age", "height", "weight", "gender"]
data = df[features].dropna(subset=["age"]).copy()

numeric = ["age", "height", "weight"]
categorical = ["gender"]

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
])

X = preprocessor.fit_transform(data)

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X)



pca = PCA(n_components=2, random_state=42)
X_2d = pca.fit_transform(X)

joblib.dump(
    {
        "model": kmeans,
        "preprocessor": preprocessor,
        "pca": pca if "pca" in globals() else None,
        "features": features
    },
    ROOT / "models/kmeans_clustering.joblib"
)

print("KMeans model saved successfully!")
data["cluster"] = clusters

print("\n========== CLUSTERING RESULTS ==========")
print(data["cluster"].value_counts().sort_index())
print("\nPCA explained variance:", round(pca.explained_variance_ratio_.sum(), 4))

plt.figure(figsize=(10, 6))
plt.scatter(X_2d[:, 0], X_2d[:, 1], c=clusters, s=8, alpha=0.6)
plt.title("Olympic Athletes - KMeans Clusters (PCA)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.savefig(ROOT / "reports/figures/athlete_clusters.png", dpi=150)
plt.close()

print("\nClustering plot saved successfully!")
