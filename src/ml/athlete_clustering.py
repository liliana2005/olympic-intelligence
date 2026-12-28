import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import silhouette_score, davies_bouldin_score

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "raw" / "athletes.csv"
MODEL_PATH = ROOT / "models" / "kmeans_clustering.joblib"
OUTPUT_PATH = ROOT / "data" / "processed" / "athlete_clusters.csv"


def generate_clusters():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    df = df[df["function"] == "Athlete"].copy()
    df["birth_date"] = pd.to_datetime(df["birth_date"], errors="coerce")
    df["age"] = (
        pd.Timestamp("2024-07-26") - df["birth_date"]
    ).dt.days / 365.25

    df["height"] = df["height"].replace(0, np.nan)
    df["weight"] = df["weight"].replace(0, np.nan)

    features = ["age", "height", "weight", "gender"]
    data = df.dropna(subset=["age"]).copy()

    print(f"Number of athletes: {len(data)}")

    print("Loading trained K-Means model...")
    bundle = joblib.load(MODEL_PATH)

    X = bundle["preprocessor"].transform(data[features])
    labels = bundle["model"].predict(X)

    X_dense = X.toarray() if hasattr(X, "toarray") else X
    coordinates = bundle["pca"].transform(X_dense)

    result = pd.DataFrame({
        "name": data["name"].values,
        "sport": data["disciplines"].values,
        "country": data["country"].values,
        "age": data["age"].values,
        "height": data["height"].values,
        "weight": data["weight"].values,
        "gender": data["gender"].values,
        "cluster": labels,
        "pca_1": coordinates[:, 0],
        "pca_2": coordinates[:, 1],
    })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False)

    print("\n--- Clustering evaluation ---")

    silhouette = silhouette_score(
        X, labels,
        sample_size=min(3000, len(labels)),
        random_state=42
    )
    db_index = davies_bouldin_score(X, labels)

    print(f"Silhouette Score: {silhouette:.4f}")
    print(f"Davies-Bouldin Index: {db_index:.4f}")

    print("\n--- Cluster distribution ---")
    print(result["cluster"].value_counts().sort_index())

    print(
        f"\nPCA explained variance: "
        f"{bundle['pca'].explained_variance_ratio_.sum():.4f}"
    )

    print(f"\nCSV saved to: {OUTPUT_PATH}")
    print(f"Output shape: {result.shape}")

    return result


if __name__ == "__main__":
    generate_clusters()
