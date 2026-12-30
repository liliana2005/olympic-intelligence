---
title: Olympic Intelligence
emoji: 🏅
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
---

# 🏅 Olympic Intelligence

### AI-Powered Olympic Scouting, Discovery & Decision Intelligence

Olympic Intelligence is an interactive Data Science and Machine Learning platform built around the **Paris 2024 Olympic Games**. It combines data analytics, predictive modeling, explainable AI, and interactive missions to explore athletes, discover patterns, and investigate Olympic data.

---

## 🎯 Project Overview

The project aims to transform Olympic data into an interactive discovery and decision-support experience.

It provides:
- Interactive Olympic statistics and visualizations.
- Machine Learning models for sports classification.
- Athlete similarity and clustering analysis.
- Explainable predictions using SHAP.
- Prediction monitoring and logging.
- Interactive Olympic investigation missions.

## ✨ Main Features

### 📊 1. Olympic Analytics Dashboard
- Medal statistics and country rankings.
- Athlete demographics and physical characteristics.
- Gender and age distributions.
- Sports participation and competition insights.

### 🤖 2. AI Missions

**Mission 1 — The Unknown Champion**
- Guess an athlete's Olympic discipline.
- Compare human predictions with the Random Forest model.
- Reveal the athlete and track scores.

**Mission 2 — Discover Your Olympic Discipline**
- Enter an athlete profile.
- Get the Top 3 predicted sports using XGBoost.

**Mission 3 — Find Your Olympic Twin**
- Retrieve athletes with similar profiles using K-Nearest Neighbors.

**Mission 4 — Find the Hidden Pattern**
- Explore athlete clusters using K-Means.
- Visualize profiles with Principal Component Analysis (PCA).

**Mission 5 — Olympic Detective**
- Investigate countries, medals, sports, and athlete demographics.

**Mission 6 — Olympic History Reimagined**
- Simulate hypothetical medal outcomes.
- Compare alternative country rankings.

*Simulated medal outcomes are hypothetical and do not represent actual Olympic records.*

### 🧠 3. Explainable AI & Monitoring
- SHAP-based explanations to understand the features influencing predictions.
- Top feature contributions for individual predictions.
- CSV-based prediction logging.
- Tracking of predicted sports, model scores, Top 3 outputs, and end-to-end prediction duration.

---

## 🧰 Technologies

| Category | Technologies |
|---|---|
| Programming | Python |
| Application | Gradio |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly, Matplotlib |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Model Persistence | Joblib |
| Experiment Tracking | Weights & Biases |
| Version Control | Git, GitHub |

## 📁 Project Structure

```text
olympic-intelligence/
│
├── app/
│   ├── app.py
│   ├── dashboard.py
│   ├── missions.py
│   ├── ml_missions.py
│   ├── olympic_detective.py
│   └── mission_rewrite_history.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
├── notebooks/
├── reports/
│   └── figures/
│
├── src/
│   ├── analytics/
│   ├── ml/
│   └── utils/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/liliana2005/olympic-intelligence.git
cd olympic-intelligence
```

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
py -m pip install --upgrade pip
pip install -r requirements.txt
```

## 📂 Dataset Preparation

Place the required Paris 2024 CSV datasets inside:

```text
data/raw/
```

The project uses Olympic data covering athletes, medals, sports, events, venues, and related information.

Processed datasets and trained model artifacts must also be available in their expected directories.

**Note:** Some datasets and model artifacts may not be included in the Git repository. Make sure all required files are available before launching the application.

## 🚀 Run the Application

From the project root:

```bash
py -m app.app
```

Open the application at:

http://127.0.0.1:7860

---

## 🧪 Machine Learning Approach

The main sports classification task uses athlete characteristics to predict one of **45 Olympic sports**.

### Models

| Model | Purpose |
|---|---|
| Random Forest | Mystery athlete challenge |
| XGBoost | Multi-class sports classification |
| KNN | Athlete similarity retrieval |
| K-Means | Athlete clustering |
| PCA | Dimensionality reduction and visualization |

### Classification Features

The main XGBoost model uses:
- Age
- Gender
- Height
- Weight
- Country code

The preprocessing pipeline includes numerical imputation and categorical encoding.

### Experimental Results

The following experiments evaluate different feature configurations and generalization settings.

| Experiment | Accuracy | Macro F1 | Top-3 Accuracy |
|---|---:|---:|---:|
| A — Original features | 36.02% | 17.39% | 58.90% |
| C — Missingness indicators | 37.07% | 18.12% | 60.50% |
| G — Unseen countries | 26.70% | 6.35% | 42.92% |
| H — Without country code | 24.97% | 10.25% | 43.87% |

**Key findings:**

- Adding missingness indicators improved the results over the original feature configuration.
- Geographic generalization remains challenging.
- Removing country code reduced overall accuracy in the unseen-country evaluation but improved Macro F1, indicating better recognition across a wider range of sports.
- Class imbalance and incomplete athlete measurements remain important limitations.

### Explainability

SHAP is integrated to investigate the features influencing individual model predictions.

The explanations help interpret model behavior, but they do not establish causal relationships.

### Prediction Monitoring

A prediction logger records:
- Timestamp
- Predicted sport
- Model score
- Top 3 predictions
- End-to-end prediction duration

Logs are stored locally in:

```text
data/monitoring/predictions.csv
```

The recorded duration includes model loading, preprocessing, and prediction.

## 🔬 Scientific Limitations

- The dataset contains imbalanced sport classes.
- Weight measurements are available for only a small subset of athletes.
- Missing measurements may reflect data collection practices rather than athlete characteristics.
- Generalization to unseen countries is limited.
- Model scores should not automatically be interpreted as calibrated probabilities.
- Athlete similarity and clusters do not measure talent or future performance.
- SHAP explanations describe model behavior, not causality.

## 🌐 Deployment

The Gradio application can be deployed using Hugging Face Spaces.

Deployment requires:
1. A Gradio Space.
2. Project dependencies.
3. Required datasets.
4. Trained model artifacts.
5. Any necessary environment configuration.

## 📚 Dataset Credits

This project uses Paris 2024 Olympic Games data.

**Original dataset:** [Insert the exact dataset provider, name, and source URL.]

Please consult the original dataset documentation for licensing and attribution requirements.

## 👥 Team

**Olympic Intelligence — Academic Data Science & Machine Learning Project**

- **Rim Bouhafs:** Gradio application development, dashboard integration, analytics presentation, and AI mission interfaces.
- **Liliana:** Machine Learning development, model training, evaluation, explainability, and prediction monitoring.

---

*Built with Python, Data Science, Machine Learning, and Gradio.*