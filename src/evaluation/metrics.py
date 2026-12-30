"""Binary metrics for decisions and continuous anomaly scores."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def metrics(
    target: np.ndarray, score: np.ndarray, pred: np.ndarray | None = None
) -> dict:
    """Calculate class-1 precision/recall and equal-weight class averages."""
    if pred is None:
        pred = (np.asarray(score) > 0.5).astype(int)
    p, r, f, n = precision_recall_fscore_support(
        target, pred, labels=[0, 1], zero_division=0
    )
    cm = confusion_matrix(target, pred, labels=[0, 1])
    return dict(
        n=len(target),
        accuracy=accuracy_score(target, pred),
        balanced_accuracy=balanced_accuracy_score(target, pred),
        macro_f1=f1_score(
            target, pred, labels=[0, 1], average="macro", zero_division=0
        ),
        precision=p[1],
        recall=r[1],
        auroc=roc_auc_score(target, score) if len(set(target)) == 2 else None,
        healthy_precision=p[0],
        healthy_recall=r[0],
        healthy_f1=f[0],
        healthy_n=int(n[0]),
        anomaly_f1=f[1],
        anomaly_n=int(n[1]),
        tn=int(cm[0, 0]),
        fp=int(cm[0, 1]),
        fn=int(cm[1, 0]),
        tp=int(cm[1, 1]),
    )
