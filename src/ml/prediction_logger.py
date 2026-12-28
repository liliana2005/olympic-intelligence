import csv
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG_PATH = ROOT / "data" / "monitoring" / "predictions.csv"

FIELDS = [
    "timestamp",
    "predicted_sport",
    "model_score",
    "top_3",
    "latency_ms",
]


def log_prediction(predictions, latency_ms):
    """Save prediction metadata locally for monitoring."""

    if not predictions:
        raise ValueError("Predictions cannot be empty.")

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    file_exists = LOG_PATH.exists()

    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "predicted_sport": predictions[0]["sport"],
        "model_score": predictions[0]["confidence"],
        "top_3": json.dumps(predictions, ensure_ascii=False),
        "latency_ms": round(float(latency_ms), 3),
    }

    with LOG_PATH.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)

    return row
