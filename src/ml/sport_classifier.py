
import joblib
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from src.ml.preprocessing import (
    load_and_prepare_data,
    build_preprocessor,
    FEATURES
)
from src.ml.evaluation import evaluate_classifier


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models/xgboost_sport_classifier.joblib"


def train_sport_classifier(model_path=MODEL_PATH):
    """Train, evaluate and save the optimized XGBoost classifier."""

    # 1. Load and prepare data
    X, y = load_and_prepare_data()

    # 2. Encode target labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # 3. Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )

    # 4. Preprocessing
    preprocessor = build_preprocessor()

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # 5. Train XGBoost
    model = XGBClassifier(
        n_estimators=800,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=len(label_encoder.classes_),
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train_processed, y_train)

    # 6. Predictions
    y_pred = model.predict(X_test_processed)
    y_proba = model.predict_proba(X_test_processed)

    # 7. Evaluation
    metrics = evaluate_classifier(
        y_test,
        y_pred,
        y_proba,
        labels=np.arange(len(label_encoder.classes_))
    )

    # 8. Save model bundle
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump({
        "model": model,
        "preprocessor": preprocessor,
        "label_encoder": label_encoder,
        "features": FEATURES
    }, model_path)

    print(f"\nModel saved: {model_path}")

    return model, preprocessor, label_encoder, metrics


if __name__ == "__main__":
    train_sport_classifier()
