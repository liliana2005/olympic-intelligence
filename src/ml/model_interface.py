import ast
import pandas as pd
from pathlib import Path
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score,f1_score, classification_report,top_k_accuracy_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
import os
from functools import lru_cache
from huggingface_hub import hf_hub_download


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "athletes_clean.csv"
MODEL_PATH = PROJECT_ROOT / "data" / "processed" / "logistic_regression_baseline.joblib"


RANDOM_FOREST_PATH = (
    PROJECT_ROOT / "data" / "processed" / "random_forest_baseline.joblib"
)

MODEL_REPO_ID = "rimbouhafs/olympic-intelligence-models"


@lru_cache(maxsize=1)
def load_random_forest():
    if RANDOM_FOREST_PATH.exists():
        model_path = RANDOM_FOREST_PATH
    else:
        model_path = hf_hub_download(
            repo_id=MODEL_REPO_ID,
            filename="random_forest_baseline.joblib",
            repo_type="model",
        )

    return joblib.load(model_path)



def prepare_data():
    df = pd.read_csv(DATA_PATH)
    # Convert list-like discipline strings into lists.
    df["discipline_list"] = df["disciplines"].apply( lambda value: ast.literal_eval(value))
    # Use the first listed discipline as the primary target.
    df["target"] = df["discipline_list"].apply( lambda disciplines: disciplines[0])
    features = ["gender", "age", "height"]
    X = df[features].copy()
    y = df["target"].copy()
    return X, y


def build_model():
    numeric_features = ["age", "height"]
    categorical_features = ["gender"]
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median",add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("classifier",LogisticRegression(max_iter=2000,class_weight="balanced",random_state=42,),),
        ]
    )
    return model


def train_baseline():
    X, y = prepare_data()
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.20,random_state=42,stratify=y,)

    model = build_model()
    # Train the complete preprocessing + classification pipeline.
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test,predictions,average="macro",zero_division=0,)
    weighted_f1 = f1_score(y_test,predictions,average="weighted",zero_division=0,)

    report = classification_report(y_test,predictions,zero_division=0,)

    # Save the complete pipeline.
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    results = {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "number_of_classes": y.nunique(),
        "classification_report": report,
    }
    return model, results

def train_random_forest():
    X, y = prepare_data()
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.20,random_state=42,stratify=y,)

    model = Pipeline(
        steps=[
            ("preprocessing",build_model().named_steps["preprocessing"]),
            (
                "classifier",
                RandomForestClassifier(n_estimators=300,max_depth=15,min_samples_split=5, class_weight="balanced",random_state=42,n_jobs=-1,),
            ),
        ]
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    top3_accuracy = top_k_accuracy_score(y_test,probabilities,k=3,labels=model.classes_)
    accuracy = accuracy_score(y_test, predictions)

    macro_f1 = f1_score(y_test,predictions,average="macro",zero_division=0,)

    weighted_f1 = f1_score(y_test, predictions, average="weighted", zero_division=0,)
    

    print("\nRANDOM FOREST BASELINE")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")
    print(f"Top-3 Accuracy: {top3_accuracy:.4f}")

    MODEL_PATH = (PROJECT_ROOT / "data" / "processed" / "random_forest_baseline.joblib")
    joblib.dump(model, MODEL_PATH)
    print(f"\nRandom Forest saved to: {MODEL_PATH}")
    return model


if __name__ == "__main__":
    train_random_forest()
    
def predict_top3(gender, age, height):
    model = load_random_forest()

    athlete = pd.DataFrame([{
        "gender": gender,
        "age": age,
        "height": height
    }])

    probabilities = model.predict_proba(athlete)[0]
    top_indices = probabilities.argsort()[-3:][::-1]

    results = []
    for index in top_indices:
        results.append({
            "discipline": model.classes_[index],
            "probability": round(float(probabilities[index]) * 100, 2)
        })

    return results
    model_path = (PROJECT_ROOT/ "data" / "processed" / "random_forest_baseline.joblib")
    model = joblib.load(model_path)
    athlete = pd.DataFrame([{
        "gender": gender,
        "age": age,
        "height": height
    }])

    probabilities = model.predict_proba(athlete)[0]
    top_indices = probabilities.argsort()[-3:][::-1]
    results = []
    for index in top_indices:
        results.append({
            "discipline": model.classes_[index],
            "probability": round(float(probabilities[index]) * 100, 2)
        })
    return results