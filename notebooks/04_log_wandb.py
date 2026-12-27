
from pathlib import Path
import wandb

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

ENTITY = "bouhafsrim-student-doctor-network"
PROJECT = "olympic-intelligence"

# ==========================================
# 2. EXPERIMENTS INFORMATION
# ==========================================

experiments = [
    {
        "name": "ExtraTrees-Baseline",
        "model_path": ROOT / "models" / "sport_classifier_enriched.joblib",
        "metrics": {
            "accuracy": 0.2215,
            "macro_f1": 0.1558,
            "top3_accuracy": 0.4503,
        },
        "config": {
            "algorithm": "ExtraTreesClassifier",
            "n_estimators": 400,
            "min_samples_leaf": 3,
            "class_weight": "balanced",
            "random_state": 42,
            "missing_indicators": False,
            "num_classes": 45,
        },
    },
    {
        "name": "XGBoost-Best-Model",
        "model_path": ROOT / "models" / "xgboost_sport_classifier.joblib",
        "metrics": {
    "accuracy": 0.3602,
    "macro_f1": 0.1739,
    "top3_accuracy": 0.589
},
        "config": {
            "algorithm": "XGBClassifier",
            "n_estimators": 400,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "num_classes": 45,
        },
    },
]

# ==========================================
# 3. LOG EXPERIMENTS IN W&B
# ==========================================

for experiment in experiments:

    model_path = experiment["model_path"]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    print(f"\nLogging: {experiment['name']}")

    with wandb.init(
        entity=ENTITY,
        project=PROJECT,
        name=experiment["name"],
        job_type="model-evaluation",
        config=experiment["config"],
    ) as run:

        # Log evaluation metrics
        run.log(experiment["metrics"])

        print("Metrics logged successfully.")
        print("Model file verified:", model_path.name)
        print("Run URL:", run.url)

print("\nAll experiments logged successfully!")
