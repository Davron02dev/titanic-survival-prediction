# Titanic Survival Prediction — Logistic Regression

Binary classification model predicting passenger survival on the Titanic using Logistic Regression in Python.

## Overview
- **Dataset:** Titanic (`data/titanic.csv`, 891 passengers)
- **Preprocessing:** Median imputation for `age` and `fare`, mode imputation for `embarked`, binary encoding for `sex`, one-hot encoding for `embarked`
- **Feature Engineering:** Created `family_size` (`sibsp + parch + 1`), `is_alone`, and `fare_per_person`, standardized with `StandardScaler` inside a scikit-learn `Pipeline`
- **Tools:** `pandas`, `NumPy`, `scikit-learn`, `Matplotlib`, `seaborn`

## Model Performance (80/20 Stratified Split)

| Metric | Score |
|---|---|
| **Accuracy** | **79.33%** |
| **Precision** | **75.00%** |
| **Recall** | **69.57%** |
| **F1 Score** | **72.18%** |
| **ROC-AUC** | **0.8457** |

## Project Structure
```
titanic-survival-prediction/
├── data/titanic.csv
├── images/
│   ├── confusion_matrix.png
│   └── roc_curve.png
├── notebooks/titanic_survival_prediction.ipynb
├── src/train.py
└── requirements.txt
```

## Run Locally
```bash
pip install -r requirements.txt
python src/train.py
```

## Visualizations
![Confusion Matrix](images/confusion_matrix.png)
![ROC Curve](images/roc_curve.png)
