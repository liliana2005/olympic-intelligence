from pathlib import Path
import sys

# Add project root to Python path
ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ml.prediction import predict

# Example athlete
result = predict(
    age=25,
    gender="Male",
    height=180,
    weight=75,
    country_code="USA"
)

print("========== SPORT PREDICTION ==========")

for i, prediction in enumerate(result, start=1):
    print(
        f"{i}. {prediction['sport']} "
        f"({prediction['confidence']}%)"
    )
