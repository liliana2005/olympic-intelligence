import shap
import numpy as np
import pandas as pd

from functools import lru_cache
from src.ml.prediction import load_model


@lru_cache(maxsize=1)
def load_explainer():
    """Reuse the production model and cache its SHAP explainer."""

    model, preprocessor, label_encoder, features = load_model()

    explainer = shap.TreeExplainer(model)

    return model, preprocessor, label_encoder, features, explainer



def explain_prediction(age, gender, height, country_code, top_k=5):
    """Explain the predicted sport using SHAP contributions."""

    model, preprocessor, label_encoder, features, explainer = load_explainer()

    athlete = pd.DataFrame([{
        "age": age,
        "gender": gender,
        "height": height,
        "country_code": country_code
    }], columns=features)

    X = preprocessor.transform(athlete)

    probabilities = model.predict_proba(X)[0]
    predicted_index = int(np.argmax(probabilities))

    predicted_sport = label_encoder.inverse_transform(
        [predicted_index]
    )[0]

    shap_values = explainer.shap_values(X)

    contributions = shap_values[0, :, predicted_index]
    feature_names = preprocessor.get_feature_names_out()
    
    top_indices = np.argsort(np.abs(contributions))[::-1][:top_k]

    explanation = []

    for index in top_indices:
        name = feature_names[index]

        if name == "numeric__age":
            display_name = "Age"
        elif name == "numeric__height":
            display_name = "Height"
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
