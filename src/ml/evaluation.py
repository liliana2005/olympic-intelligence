
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    top_k_accuracy_score,
    classification_report
)


def evaluate_classifier(y_true, y_pred, y_proba, labels=None):
    """
    Evaluate a classification model.

    Returns:
        dict: Accuracy, Macro F1 and Top-3 Accuracy.
    """

    if labels is None:
        labels = np.unique(y_true)

    metrics = {
        "accuracy": round(
            accuracy_score(y_true, y_pred), 4
        ),
        "macro_f1": round(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            ), 4
        ),
        "top3_accuracy": round(
            top_k_accuracy_score(
                y_true,
                y_proba,
                k=3,
                labels=labels
            ), 4
        )
    }

    print("\n========== MODEL EVALUATION ==========")

    for name, value in metrics.items():
        print(f"{name}: {value}")

    print("\n========== CLASSIFICATION REPORT ==========")
    print(
        classification_report(
            y_true,
            y_pred,
            zero_division=0
        )
    )

    return metrics
