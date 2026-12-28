import joblib
import shap
import numpy as np
import pandas as pd

from functools import lru_cache
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "xgboost_sport_classifier.joblib"


@lru_cache(maxsize=1)
def load_explainer():
    """Load the production model and its SHAP explainer once."""
    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    explainer = shap.TreeExplainer(model)

    return bundle, explainer


def explain_prediction(age, gender, height, weight, country_code, top_k=5):
    """Explain the predicted sport using SHAP contributions."""

    bundle, explainer = load_explainer()

    features = bundle["features"]

    athlete = pd.DataFrame([{
        "age": age,
        "gender": gender,
        "height": height,
        "weight": weight,
        "country_code": country_code
    }], columns=features)

    X = bundle["preprocessor"].transform(athlete)

    probabilities = bundle["model"].predict_proba(X)[0]
    predicted_index = int(np.argmax(probabilities))

    predicted_sport = bundle["label_encoder"].inverse_transform(
        [predicted_index]
    )[0]

    shap_values = explainer.shap_values(X)

    contributions = shap_values[0, :, predicted_index]
    feature_names = bundle["preprocessor"].get_feature_names_out()

    top_indices = np.argsort(np.abs(contributions))[::-1][:top_k]

    explanation = []

    for index in top_indices:
        name = feature_names[index]

        if name == "numeric__age":
            display_name = "Age"
        elif name == "numeric__height":
            display_name = "Height"
        elif name == "numeric__weight":
            display_name = "Weight"
        elif name.startswith("categorical__country_code_"):
            display_name = "Country: " + name.split("_")[-1]
        elif name.startswith("categorical__gender_"):
            display_name = "Gender: " + name.split("_")[-1]
        else:
            display_name = name

        value = float(contributions[index])

        explanation.append({
            "feature": display_name,
            "contribution": round(value, 5),
            "impact": "Positive" if value > 0 else "Negative"
        })

    return {
        "sport": predicted_sport,
        "model_score": round(float(probabilities[predicted_index]) * 100, 2),
        "explanation": explanation
    }
