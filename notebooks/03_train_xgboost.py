
import ast
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    top_k_accuracy_score
)
from xgboost import XGBClassifier

# 1. Load data
DATA_PATH = Path("data/raw/athletes.csv")
df = pd.read_csv(DATA_PATH)

# 2. Prepare target and features
df["sport"] = df["disciplines"].apply(
    lambda x: ast.literal_eval(x)[0] if pd.notna(x) else None
)

df["birth_date"] = pd.to_datetime(df["birth_date"], errors="coerce")
reference_date = pd.Timestamp("2024-07-26")
df["age"] = (reference_date - df["birth_date"]).dt.days / 365.25

df = df[df["function"] == "Athlete"].copy()
df["height"] = df["height"].replace(0, np.nan)
df["weight"] = df["weight"].replace(0, np.nan)

features = ["age", "gender", "height", "weight", "country_code"]
df = df.dropna(subset=["sport", "age", "gender", "country_code"])

X = df[features]
y = df["sport"]

# 3. Encode target labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# 4. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# 5. Preprocessing
numeric_features = ["age", "height", "weight"]
categorical_features = ["gender", "country_code"]

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# 6. Train XGBoost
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

# 7. Evaluate
y_pred = model.predict(X_test_processed)
y_proba = model.predict_proba(X_test_processed)

print("\n========== XGBOOST RESULTS ==========")
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Macro F1:", round(f1_score(y_test, y_pred, average="macro"), 4))
print(
    "Top-3 Accuracy:",
    round(top_k_accuracy_score(
        y_test, y_proba,
        k=3,
        labels=np.arange(len(label_encoder.classes_))
    ), 4)
)

# 8. Save model and preprocessing
Path("models").mkdir(exist_ok=True)

joblib.dump({
    "model": model,
    "preprocessor": preprocessor,
    "label_encoder": label_encoder,
    "features": features
}, "models/xgboost_sport_classifier.joblib")

print("\nXGBoost model saved successfully!")
