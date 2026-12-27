# Olympic Intelligence

AI-Powered Olympic Scouting, Discovery & Decision Intelligence.

An interactive Olympic analytics and machine learning platform based on Paris 2024 data.

## Features

- Olympic medal statistics and country rankings.
- Athlete demographics and physical characteristics.
- Competition schedules and venues.
- Random Forest: Unknown Champion discipline prediction.
- XGBoost: Sport prediction from athlete profiles.
- KNN: Similar athlete recommendations.
- KMeans: Athlete profile clustering.

## Project Structure

- app/: Gradio dashboard and ML interfaces.
- data/raw/: Raw datasets (not included).
- data/processed/: Generated datasets.
- models/: Selected trained models.
- notebooks/: Exploration, training and evaluation.
- src/analytics/: Analytics modules.
- src/ml/: Machine learning modules.
- src/utils/: Shared utilities.

## Installation

1. Create a virtual environment: py -m venv .venv
2. Activate it: .venv\Scripts\Activate.ps1
3. Install dependencies: py -m pip install -r requirements.txt

## Dataset Preparation

Place the required Olympic CSV files in data/raw/.

Run: py -m src.analytics.athletes

## Random Forest Model

Run: py -m src.ml.model_interface

## Launch Dashboard

Run: py -m app.app

Open http://127.0.0.1:7860

## Technologies

Python, Pandas, NumPy, Scikit-learn, XGBoost, Gradio, Plotly, Matplotlib, SHAP and Joblib.

## Team

Academic Data Science and Machine Learning Project.
