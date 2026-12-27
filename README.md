# 🏅 Olympic Intelligence

### AI-Powered Olympic Scouting, Discovery & Decision Intelligence

An interactive analytics and machine learning platform built around the **Paris 2024 Olympic Games**. Explore Olympic data, discover athlete profiles, investigate hidden patterns, and experiment with AI-powered scenarios.

---

## 🎯 Project Overview

Olympic Intelligence transforms Olympic data into an interactive discovery and decision-support experience.

The platform combines data analytics, machine learning, and interactive visualizations to help users explore athletes, countries, sports, medals, and competition patterns.

## ✨ Features

### 📊 1. Olympic Analytics Dashboard

Explore Paris 2024 through interactive visualizations:

- Medal statistics and country rankings.
- Global medal distribution.
- Athlete demographics and physical characteristics.
- Gender and age distributions.
- Competition schedules and venues.

### 🤖 2. AI Missions

**Mission 1 — The Unknown Champion**

- Discover a mystery athlete using age, gender, and height.
- Guess the athlete's Olympic discipline.
- Compare your answer with the Random Forest model's Top 3 predictions.
- Reveal the athlete and track Human vs AI scores.

**Mission 2 — Discover Your Olympic Discipline**

- Enter an athlete profile.
- Receive the three most likely disciplines from the XGBoost model.
- Explore experimental model scores.

**Mission 3 — Find Your Olympic Twin**

- Enter age, gender, and height.
- Find athletes with similar profiles using K-Nearest Neighbors (KNN).
- Explore their sports and athlete information.

**Mission 4 — Find the Hidden Pattern**

- Explore athlete clusters generated using K-Means.
- Visualize athlete profiles through Principal Component Analysis (PCA).
- Investigate cluster distributions and characteristics.

**Mission 5 — Olympic Detective**

Explore guided investigations covering:

- Country medal performance.
- Olympic medal distribution.
- Sports and discipline participation.
- Athlete demographics.

**Mission 6 — Olympic History Reimagined**

- Modify hypothetical medal counts for a selected country.
- Explore how alternative medal outcomes affect country rankings.
- Compare actual and simulated leaderboards.

*All modified medal outcomes are hypothetical simulations, not actual Olympic records.*

## 🧰 Technologies

| Category | Technologies |
|---|---|
| Programming | Python |
| Application | Gradio |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly, Matplotlib |
| Machine Learning | Scikit-learn, XGBoost |
| Model Explainability | SHAP |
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
│
├── notebooks/
│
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

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 📂 Dataset Preparation

Place the required Paris 2024 CSV datasets inside:

```text
data/raw/
```

The application uses datasets covering:

- Athletes
- Medals and medal totals
- Events and schedules
- Venues
- Teams and other Olympic information

Processed datasets and trained model artifacts must also be available in their expected project directories.

**Important:** Raw datasets and model files may not be included in the Git repository. Obtain them from the documented project data source and ensure all required files are available before launching the application.

## 🚀 Run the Application

From the project root:

```bash
python -m app.app
```

Open the local Gradio application:

http://127.0.0.1:7860

## 🧠 Machine Learning Models

| Model | Purpose |
|---|---|
| Random Forest | Predict the discipline of a mystery athlete |
| XGBoost | Predict likely Olympic sports |
| KNN | Retrieve athletes with similar profiles |
| K-Means | Discover athlete profile clusters |
| PCA | Visualize high-dimensional athlete profiles |

### Scientific Considerations

- Model scores are experimental outputs and should not automatically be interpreted as calibrated probabilities.
- KNN uses age and height, with gender-specific comparison groups.
- Missing height measurements are median-imputed.
- Weight is excluded from KNN similarity because its coverage in the dataset is extremely limited.
- Similar physical characteristics do not establish athletic talent or future performance.
- Clustering is exploratory and does not demonstrate causation.
- Olympic History Reimagined generates hypothetical scenarios, not historical facts.

## 🌐 Deployment

The application can be deployed using **Hugging Face Spaces** with the Gradio SDK.

General deployment steps:

1. Create a new Hugging Face Space.
2. Select Gradio as the SDK.
3. Upload or connect the project repository.
4. Configure the required Python dependencies.
5. Ensure all required datasets and trained model artifacts are available.
6. Configure any required environment variables or secrets.
7. Launch and test the public application.

The deployment must include all required model and data files, or provide a reliable way to retrieve them.

## 📚 Dataset Credits

This project uses Paris 2024 Olympic Games data.

**Dataset source:** [Add the exact original dataset name, provider, and source URL here.]

Please consult the original dataset documentation for licensing, attribution, and usage conditions.

## 👥 Team

**Olympic Intelligence — Academic Data Science & Machine Learning Project**

- **Rim Bouhafs:** Gradio application development, dashboard integration, analytics presentation, and AI mission interfaces.
- **Liliana:** Machine learning development, model training, evaluation, and experiment tracking.

---

*Built with Python, Gradio, Data Science and Machine Learning.*