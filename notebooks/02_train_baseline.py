
import pandas as pd
import ast
import joblib
from sklearn.metrics import classification_report
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import shap
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    top_k_accuracy_score
)

# =====================================
# 1. LOAD AND PREPARE DATA
# =====================================

DATA_DIR = Path("data/raw")

df = pd.read_csv(DATA_DIR / "athletes.csv")

def parse_discipline(value):
    try:
        parsed = ast.literal_eval(value)
        return parsed[0] if isinstance(parsed, list) and parsed else None
    except (ValueError, SyntaxError, TypeError):
        return None

df["sport"] = df["disciplines"].apply(parse_discipline)

df["birth_date"] = pd.to_datetime(
    df["birth_date"], errors="coerce"
)

reference_date = pd.Timestamp("2024-07-26")

df["age"] = (
    (reference_date - df["birth_date"]).dt.days / 365.25
)

df = df[df["function"] == "Athlete"].copy()

# Replace invalid physical values with NaN
df["height"] = df["height"].replace(0, float("nan"))
df["weight"] = df["weight"].replace(0, float("nan"))

df = df.dropna(
    subset=["sport", "age", "gender", "country_code"]
)

# =====================================
# 2. FEATURES
# =====================================

features = ["age", "gender", "height", "weight", "country_code"]
#features = ["age", "gender", "height", "weight"]
X = df[features]
y = df["sport"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# =====================================
# 3. PREPROCESSING
# =====================================

numeric_features = ["age", "height", "weight"]
categorical_features = ["gender", "country_code"]
#categorical_features = ["gender"]
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=False))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# =====================================
# 4. DUMMY BASELINE
# =====================================

dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)

dummy_pred = dummy.predict(X_test)

print("\n========== DUMMY ==========")
print("Accuracy:", round(
    accuracy_score(y_test, dummy_pred), 4
))
print("Macro F1:", round(
    f1_score(y_test, dummy_pred,
             average="macro", zero_division=0), 4
))

# =====================================
# 5. ENRICHED RANDOM FOREST
# =====================================

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", ExtraTreesClassifier(
    n_estimators=400,
    min_samples_leaf=3,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
))
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)

# =====================================
# 6. EVALUATION
# =====================================

accuracy = accuracy_score(y_test, predictions)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

top3 = top_k_accuracy_score(
    y_test,
    probabilities,
    k=3,
    labels=model.classes_
)

print("\n========== ENRICHED RANDOM FOREST ==========")
print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))
print("Top-3 Accuracy:", round(top3, 4))

print("\n========== CLASSIFICATION REPORT ==========")

print(classification_report(
    y_test,
    predictions,
    zero_division=0
))
# =====================================
# 7. SAVE MODEL
# =====================================

Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/sport_classifier_enriched.joblib")

print("\nEnriched model saved successfully!")
# =====================================
# 8. FEATURE IMPORTANCE
# =====================================

print("\n========== PERMUTATION IMPORTANCE ==========")

result = permutation_importance(
    model,
    X_test,
    y_test,
    n_repeats=5,
    random_state=42,
    scoring="f1_macro",
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "Feature": X_test.columns,
    "Importance": result.importances_mean
}).sort_values(by="Importance", ascending=False)

print(importance_df)# =====================================
# 9. PLOT FEATURE IMPORTANCE
# =====================================

plt.figure(figsize=(9, 5))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Decrease in Macro F1")
plt.title("Permutation Feature Importance")
plt.gca().invert_yaxis()

plt.tight_layout()

Path("reports/figures").mkdir(
    parents=True,
    exist_ok=True
)

plt.savefig(
    "reports/figures/feature_importance.png",
    dpi=300
)

#plt.show()
# =====================================
# 10. SHAP EXPLAINABILITY
# =====================================

print("\n========== SHAP EXPLAINABILITY ==========")

# Take a small sample to reduce computation time
X_sample = X_test.sample(n=min(10, len(X_test)), random_state=42)

# Apply the same preprocessing used during training
from scipy import sparse

X_sample_transformed = model.named_steps[
    "preprocessor"
].transform(X_sample)

# Convertir en matrice dense si nÃ©cessaire
if sparse.issparse(X_sample_transformed):
    X_sample_transformed = X_sample_transformed.toarray()

# Forcer le type numÃ©rique
X_sample_transformed = np.asarray(
    X_sample_transformed,
    dtype=np.float64
)

print("SHAP input dtype:", X_sample_transformed.dtype)
print("SHAP input shape:", X_sample_transformed.shape)

# Get transformed feature names
feature_names = model.named_steps[
    "preprocessor"
].get_feature_names_out()

# Extract the trained ExtraTrees classifier
classifier = model.named_steps["classifier"]

# Create SHAP explainer
# SÃ©lectionner 50 athlÃ¨tes comme donnÃ©es de rÃ©fÃ©rence
X_background = X_train.sample(
    n=min(50, len(X_train)),
    random_state=42
)

# Appliquer le mÃªme prÃ©traitement
X_background_transformed = model.named_steps[
    "preprocessor"
].transform(X_background)

if sparse.issparse(X_background_transformed):
    X_background_transformed = X_background_transformed.toarray()

X_background_transformed = np.asarray(
    X_background_transformed,
    dtype=np.float64
)

# CrÃ©er un explicateur basÃ© sur les probabilitÃ©s
explainer = shap.TreeExplainer(
    classifier,
    data=X_background_transformed,
    feature_perturbation="interventional",
    model_output="probability"
)

# Calculer les contributions SHAP
shap_values = explainer.shap_values(
    X_sample_transformed
)

print("New SHAP shape:", shap_values.shape)
# Handle multiclass SHAP output
if isinstance(shap_values, list):
    values = abs(shap_values[0])
    for class_values in shap_values[1:]:
        values += abs(class_values)
    shap_importance = values.mean(axis=0) / len(shap_values)

else:
    values = shap_values.values if hasattr(
        shap_values, "values"
    ) else shap_values

    if values.ndim == 3:
        shap_importance = abs(values).mean(axis=(0, 2))
    else:
        shap_importance = abs(values).mean(axis=0)

print("\n========== SHAP DEBUG ==========")

print("Type:", type(shap_values))

if isinstance(shap_values, list):
    print("Number of classes:", len(shap_values))
    print("First class shape:", shap_values[0].shape)
else:
    print("SHAP shape:", shap_values.shape)
# 2. Calculer l'importance globale des variables
shap_importance = np.abs(shap_values).mean(axis=(0, 2))
# Build importance table
shap_df = pd.DataFrame({
    "Feature": feature_names,
    "SHAP Importance": shap_importance
}).sort_values(
    by="SHAP Importance",
    ascending=False
)

print("\nTop 15 SHAP Features:")
print(shap_df.head(15).to_string(index=False))


# CrÃ©er un DataFrame des importances
shap_df = pd.DataFrame({
    "Feature": feature_names,
    "SHAP Importance": shap_importance
})

# Trier les 15 variables les plus importantes
shap_df = shap_df.sort_values(
    by="SHAP Importance",
    ascending=True
).tail(15)

# Visualisation
plt.figure(figsize=(10, 7))

plt.barh(
    shap_df["Feature"],
    shap_df["SHAP Importance"]
)

plt.xlabel("Mean Absolute SHAP Value")
plt.title("Top 15 SHAP Feature Importance")
plt.tight_layout()

# Sauvegarder
plt.savefig(
    "reports/figures/shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    "reports/figures/shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()
