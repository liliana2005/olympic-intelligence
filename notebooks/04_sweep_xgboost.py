
import ast
import numpy as np
import pandas as pd
import wandb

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


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/raw/athletes.csv"

ENTITY = "bouhafsrim-student-doctor-network"
PROJECT = "olympic-intelligence"

RANDOM_STATE = 42
MAX_SWEEP_RUNS = 30


# ==========================================
# 2. LOAD AND PREPARE DATA
# ==========================================

print("Loading Olympic athletes dataset...")

df = pd.read_csv(DATA_PATH)

def extract_first_sport(value):
    try:
        disciplines = ast.literal_eval(value)
        return disciplines[0] if disciplines else None
    except (ValueError, SyntaxError, TypeError):
        return None


df["sport"] = df["disciplines"].apply(extract_first_sport)

df["birth_date"] = pd.to_datetime(
    df["birth_date"], errors="coerce"
)

reference_date = pd.Timestamp("2024-07-26")

df["age"] = (
    reference_date - df["birth_date"]
).dt.days / 365.25

df = df[df["function"] == "Athlete"].copy()

df["height"] = df["height"].replace(0, np.nan)
df["weight"] = df["weight"].replace(0, np.nan)

features = [
    "age",
    "gender",
    "height",
    "weight",
    "country_code"
]

df = df.dropna(
    subset=["sport", "age", "gender", "country_code"]
)

X = df[features]
y = df["sport"]

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

num_classes = len(label_encoder.classes_)

print("Dataset:", X.shape)
print("Number of sports:", num_classes)


# ==========================================
# 3. TRAIN / VALIDATION / TEST SPLIT
# ==========================================

# First: 80% development, 20% final test
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y_encoded
)

# Second: 80% training, 20% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y_dev
)

print("\nData split:")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Final test:", X_test.shape)


# ==========================================
# 4. SWEEP CONFIGURATION
# ==========================================

sweep_config = {
    "method": "random",

    "metric": {
        "name": "val_macro_f1",
        "goal": "maximize"
    },

    "parameters": {
        "n_estimators": {
            "values": [200, 400, 600, 800]
        },

        "max_depth": {
            "values": [3, 4, 5, 6, 8]
        },

        "learning_rate": {
            "values": [0.01, 0.03, 0.05, 0.1]
        },

        "subsample": {
            "values": [0.7, 0.8, 0.9, 1.0]
        },

        "colsample_bytree": {
            "values": [0.6, 0.7, 0.8, 1.0]
        }
    }
}


# ==========================================
# 5. TRAIN ONE SWEEP RUN
# ==========================================

def train_sweep():

    with wandb.init(
        job_type="xgboost-sweep"
    ) as run:

        config = run.config

        print("\n========== NEW SWEEP RUN ==========")
        print("Run:", run.name)
        print("Parameters:", dict(config))

        # Preprocessing is fitted ONLY on training data
        numeric_features = ["age", "height", "weight"]
        categorical_features = ["gender", "country_code"]

        numeric_transformer = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            )
        ])

        categorical_transformer = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ])

        preprocessor = ColumnTransformer([
            (
                "numeric",
                numeric_transformer,
                numeric_features
            ),
            (
                "categorical",
                categorical_transformer,
                categorical_features
            )
        ])

        X_train_processed = preprocessor.fit_transform(X_train)
        X_val_processed = preprocessor.transform(X_val)

        # XGBoost with W&B-selected hyperparameters
        model = XGBClassifier(
            n_estimators=config.n_estimators,
            max_depth=config.max_depth,
            learning_rate=config.learning_rate,
            subsample=config.subsample,
            colsample_bytree=config.colsample_bytree,
            objective="multi:softprob",
            num_class=num_classes,
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        model.fit(
            X_train_processed,
            y_train
        )

        # Validation predictions
        y_pred = model.predict(X_val_processed)
        y_proba = model.predict_proba(X_val_processed)

        # Validation metrics
        val_accuracy = accuracy_score(y_val, y_pred)

        val_macro_f1 = f1_score(
            y_val,
            y_pred,
            average="macro"
        )

        val_top3 = top_k_accuracy_score(
            y_val,
            y_proba,
            k=3,
            labels=np.arange(num_classes)
        )

        # Log metrics to W&B
        run.log({
            "val_accuracy": val_accuracy,
            "val_macro_f1": val_macro_f1,
            "val_top3_accuracy": val_top3
        })

        print("\nValidation results:")
        print("Accuracy:", round(val_accuracy, 4))
        print("Macro F1:", round(val_macro_f1, 4))
        print("Top-3 Accuracy:", round(val_top3, 4))


# ==========================================
# 6. CREATE AND RUN SWEEP
# ==========================================

if __name__ == "__main__":

    print("\nCreating W&B Sweep...")

    sweep_id = wandb.sweep(
        sweep_config,
        entity=ENTITY,
        project=PROJECT
    )

    print("\nSweep created successfully!")
    print("Sweep ID:", sweep_id)

    print("\nStarting maximum", MAX_SWEEP_RUNS, "experiments...")

    wandb.agent(
        sweep_id,
        function=train_sweep,
        count=MAX_SWEEP_RUNS,
        entity=ENTITY,
        project=PROJECT
    )

    print("\nW&B SWEEP COMPLETED!")
