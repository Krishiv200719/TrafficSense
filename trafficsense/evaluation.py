"""Evaluation metrics for both tasks."""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

from .intensity import INTENSITY_LABELS


def regression_metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_true, y_pred),
    }


def classification_metrics(y_true, y_pred, labels=INTENSITY_LABELS) -> dict:
    """Macro averages weight Low/Medium/High equally; Recall_High is reported on its own
    because missing a high-traffic hour is the costliest error for this problem."""
    labels = list(labels)
    kw = {"labels": labels, "zero_division": 0}
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="macro", **kw),
        "Recall": recall_score(y_true, y_pred, average="macro", **kw),
        "F1": f1_score(y_true, y_pred, average="macro", **kw),
        "Recall_High": recall_score(y_true, y_pred, labels=["High"], average="macro", zero_division=0),
    }


def confusion_frame(y_true, y_pred, labels=INTENSITY_LABELS) -> pd.DataFrame:
    labels = list(labels)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(cm, index=[f"true {l}" for l in labels], columns=[f"pred {l}" for l in labels])
