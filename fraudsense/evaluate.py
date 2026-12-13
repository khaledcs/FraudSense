"""Statistical metrics for fraud models."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)


def classification_metrics(y, p, threshold: float = 0.5) -> dict:
    yhat = (np.asarray(p) >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "precision@0.5": float(precision_score(y, yhat, zero_division=0)),
        "recall@0.5": float(recall_score(y, yhat, zero_division=0)),
        "f1@0.5": float(f1_score(y, yhat, zero_division=0)),
        "brier": float(brier_score_loss(y, p)),
    }


def recall_at_fpr(y, p, fpr: float = 0.001) -> float:
    """Share of fraud caught if we may only flag fpr of genuine payments."""
    y = np.asarray(y).astype(bool)
    p = np.asarray(p)
    cut = np.quantile(p[~y], 1 - fpr)
    return float((p[y] > cut).mean())
