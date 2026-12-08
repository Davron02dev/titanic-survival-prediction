"""Titanic Survival Prediction using Logistic Regression."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "titanic.csv"
IMAGES_DIR = BASE_DIR / "images"


def load_and_prepare_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load Titanic dataset, handle missing values, encode categoricals, and engineer features."""
    df = pd.read_csv(path)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # Handle missing values
    df["age"] = df["age"].fillna(df["age"].median())
    df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])
    df["fare"] = df["fare"].fillna(df["fare"].median())

    # Encode categorical variables
    df["sex_encoded"] = df["sex"].map({"male": 0, "female": 1})
    df = pd.get_dummies(df, columns=["embarked"], drop_first=True, dtype=int)

    # Feature engineering
    df["family_size"] = df["sibsp"] + df["parch"] + 1
    df["is_alone"] = (df["family_size"] == 1).astype(int)
    df["fare_per_person"] = df["fare"] / df["family_size"]

    features = [
        "pclass",
        "sex_encoded",
        "age",
        "fare",
        "family_size",
        "is_alone",
        "fare_per_person",
        "embarked_Q",
        "embarked_S",
    ]
    return df[features], df["survived"]


def main() -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    X, y = load_and_prepare_data(DATA_PATH)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": float(accuracy_score(y_test, y_pred)),
        "Precision": float(precision_score(y_test, y_pred)),
        "Recall": float(recall_score(y_test, y_pred)),
        "F1": float(f1_score(y_test, y_pred)),
        "ROC_AUC": float(roc_auc_score(y_test, y_prob)),
    }

    print(f"Dataset shape: {X.shape}")
    print("Metrics:", {k: round(v, 4) for k, v in metrics.items()})
    print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=["Did Not Survive", "Survived"]))

    # Confusion Matrix plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Did Not Survive", "Survived"],
        yticklabels=["Did Not Survive", "Survived"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix (Accuracy = {metrics['Accuracy']:.2%})")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    # ROC Curve plot
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(6, 4.5))
    plt.plot(fpr, tpr, label=f"Logistic Regression (AUC = {metrics['ROC_AUC']:.3f})", linewidth=2)
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Titanic Survival Prediction")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "roc_curve.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
