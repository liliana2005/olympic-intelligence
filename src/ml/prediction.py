import joblib
import pandas as pd
from pathlib import Path
import time
from src.ml.prediction_logger import log_prediction
from functools import lru_cache

# Project paths
ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "xgboost_sport_classifier.joblib"

@lru_cache(maxsize=1)
def load_model():
    """Load the trained XGBoost model bundle."""
    bundle = joblib.load(MODEL_PATH)
    return (
        bundle["model"],
        bundle["preprocessor"],
        bundle["label_encoder"],
        bundle["features"]
    )


def predict(age, gender, height, country_code, top_k=3):
    """
    Predict the most likely Olympic sports for an athlete.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    model, preprocessor, label_encoder, FEATURES = load_model()

    athlete = pd.DataFrame([{
        "age": age,
        "gender": gender,
        "height": height,
        "country_code": country_code
    }], columns=FEATURES)

    X = preprocessor.transform(athlete)
    probabilities = model.predict_proba(X)[0]

    top_indices = probabilities.argsort()[-top_k:][::-1]

    results = []

    for idx in top_indices:
        sport = label_encoder.inverse_transform([idx])[0]

        results.append({
            "sport": sport,
            "confidence": round(float(probabilities[idx]) * 100, 2)
        })

    return results

def predict_with_logging(age, gender, height, country_code, top_k=3):
    start_time = time.perf_counter()

    predictions = predict(
        age, gender, height, country_code, top_k
    )

    latency_ms = (time.perf_counter() - start_time) * 1000

    try:
        log_prediction(predictions, latency_ms)
        print(f"[Prediction Logger] Saved successfully ({latency_ms:.2f} ms)")
    except Exception as exc:
        print(f"[Prediction Logger] Warning: {exc}")

    return predictions


def predict_sport(age, gender, height, country_code):
    """
    Backward-compatible function for existing integrations.
    Returns the top 3 predicted sports.
    """
    return predict(age, gender, height, country_code)


if __name__ == "__main__":
    result = predict(25, "Male", 180, "USA")

    print("\n========== SPORT PREDICTION ==========")

    for i, prediction in enumerate(result, start=1):
        print(
            f"{i}. {prediction['sport']} "
            f"({prediction['confidence']}%)"
        )
