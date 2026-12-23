"""Metrics for imbalanced, single-label multiclass classification."""

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from .schema import LABELS


def evaluate(actual, predicted) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=LABELS, zero_division=0
    )
    classes = pd.DataFrame(
        {"class": LABELS, "precision": precision, "recall": recall, "f1": f1, "support": support}
    )
    weights = support / support.sum()
    metrics = {
        "accuracy": accuracy_score(actual, predicted),
        "balanced_accuracy": balanced_accuracy_score(actual, predicted),
        "weighted_precision": precision @ weights,
        "weighted_recall": recall @ weights,
        "weighted_f1": f1 @ weights,
        "macro_f1": f1.mean(),
    }
    matrix = pd.DataFrame(
        confusion_matrix(actual, predicted, labels=LABELS), columns=LABELS, index=LABELS
    )
    return metrics, classes, matrix.rename_axis("actual").reset_index()
