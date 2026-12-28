# Model Card — Olympic Intelligence

## 1. Model Overview

| Field | Description |
|---|---|
| Model name | Olympic Sports Classifier |
| Model type | XGBoost Classifier |
| Task | Multi-class classification |
| Number of classes | 45 Olympic sports |
| Framework | XGBoost, Scikit-learn |
| Project | Olympic Intelligence |
| Version | Initial evaluated model |

## 2. Intended Use

The model predicts the most likely Olympic sport for an athlete based on their profile.

**Intended uses:**
- Educational and research exploration.
- Interactive Olympic data discovery.
- Demonstration of multi-class machine learning.
- Analysis of relationships between athlete characteristics and sports.

**Out-of-scope uses:**
- Selecting professional athletes.
- Assessing athletic talent or potential.
- Medical or fitness recommendations.
- Making decisions about an athlete's future.

## 3. Training Data

The model uses Paris 2024 Olympic athlete data.

| Property | Description |
|---|---|
| Usable athlete records | 10,921 |
| Number of target classes | 45 |
| Training/test split | 80% / 20% |
| Split strategy | Stratified random split |
| Random state | 42 |
| Reference date for age | July 26, 2024 |

The target variable is derived from the first discipline listed for each athlete.

### Input Features

| Feature | Type |
|---|---|
| Age | Numerical |
| Gender | Categorical |
| Height | Numerical |
| Weight | Numerical |
| Country code | Categorical |

## 4. Data Preprocessing

The preprocessing pipeline includes:

- Missing numerical values: median imputation.
- Missing categorical values: most frequent value imputation.
- Categorical variables: One-Hot Encoding.
- Unknown categories: handled using `handle_unknown="ignore"`.

Only records identified as athletes are retained.

Age is calculated using July 26, 2024, as the reference date.

## 5. Model Architecture and Training

The main classifier is an XGBoost multi-class model.

### Hyperparameters

| Hyperparameter | Value |
|---|---:|
| Number of estimators | 800 |
| Maximum depth | 4 |
| Learning rate | 0.1 |
| Subsample | 0.9 |
| Column subsample | 0.8 |
| Objective | multi:softprob |
| Number of classes | 45 |
| Evaluation metric | mlogloss |
| Random state | 42 |
| Number of jobs | -1 |

The trained model is saved using Joblib.

## 6. Evaluation Results

The main evaluated configuration (Experiment A) achieved the following results:

| Metric | Test Result |
|---|---:|
| Accuracy | 36.02% |
| Macro F1-score | 17.39% |
| Top-3 Accuracy | 58.90% |

Evaluation was performed on a stratified test set of 2,185 athletes.

These results indicate that the model identifies useful patterns, but its performance varies considerably across sports.

## 7. Explainability

SHAP (SHapley Additive exPlanations) is integrated into the application.

It provides:
- Feature contribution analysis.
- Individual prediction explanations.
- Insights into the factors influencing model outputs.

SHAP values explain model behavior and must not be interpreted as causal relationships.

## 8. Known Limitations and Biases

### 8.1 Class Imbalance

The dataset contains different numbers of athletes per sport. This affects the model's ability to recognize less represented classes.

### 8.2 Missing Measurements

Weight is available for only a small fraction of athletes. The available measurements are highly concentrated in Rugby Sevens.

Height measurements are also incomplete.

### 8.3 Geographic Generalization

Experiments using country-based data splitting showed substantial performance degradation on unseen countries.

Removing country code reduced overall accuracy but improved Macro F1 in this evaluation.

### 8.4 Prediction Reliability

- Model scores are not necessarily calibrated probabilities.
- Predictions should not be considered definitive.
- Results depend on the quality and representativeness of the input data.

## 9. Experimental Research

Additional experiments investigated:
- Missingness indicators.
- Feature removal.
- Geographic generalization.
- The influence of country information.

The best random-split experimental configuration (Experiment C) achieved:

| Metric | Experiment C |
|---|---:|
| Accuracy | 37.07% |
| Macro F1-score | 18.12% |
| Top-3 Accuracy | 60.50% |

### Geographic Generalization Experiments

| Configuration | Accuracy | Macro F1 | Top-3 Accuracy |
|---|---:|---:|---:|
| Experiment G — With country code | 26.70% | 6.35% | 42.92% |
| Experiment H — Without country code | 24.97% | 10.25% | 43.87% |

Removing country code reduced accuracy but improved Macro F1 and the recognition of a wider range of sports.

These experimental results are separate from the main evaluated configuration and do not automatically replace the deployed model.

## 10. Ethical Considerations

The model uses demographic and physical characteristics to predict sports.

These characteristics may reflect historical participation patterns and data collection practices rather than actual athletic ability.

Predictions must not be used to discriminate against athletes or restrict opportunities.

The system is intended for educational and exploratory purposes, not high-stakes decision-making.

## 11. Maintenance and Monitoring

Olympic Intelligence includes a prediction logging mechanism that records:

| Logged field | Description |
|---|---|
| Timestamp | Date and time of prediction |
| Predicted sport | Model's predicted discipline |
| Model score | Score associated with the prediction |
| Top-3 predictions | Three most likely predicted sports |
| Latency | End-to-end prediction duration in milliseconds |

Logs are stored locally in:

`data/monitoring/predictions.csv`

The recorded duration includes model loading, preprocessing, and prediction.

These logs can support future monitoring and analysis.

## 12. Dataset Attribution

| Field | Information |
|---|---|
| Dataset | Paris 2024 Olympic Games athlete data |
| Original provider | To be verified |
| Source URL | To be added |
| License | Refer to the original dataset documentation |

The original dataset provider, source URL, and licensing conditions must be verified before redistribution.

## 13. Conclusion

The Olympic Sports Classifier demonstrates how machine learning can support interactive exploration of Olympic athlete data.

The project combines predictive modeling, explainability, and monitoring while highlighting important challenges such as class imbalance, missing data, and geographic generalization.

Its predictions should be interpreted as exploratory outputs rather than definitive assessments of athletic ability.

---

*This Model Card documents the evaluated model and its known limitations. It should be updated whenever the model, dataset, or evaluation methodology changes.*