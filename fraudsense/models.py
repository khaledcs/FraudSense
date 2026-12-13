"""Model zoo: three supervised learners, three imbalance strategies, plus
an unsupervised Isolation Forest and a hybrid that feeds the anomaly score
into XGBoost."""
from __future__ import annotations

import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from . import config

LEARNERS = ["Logistic Regression", "Random Forest", "XGBoost"]
STRATEGIES = ["Baseline", "SMOTE", "Cost-sensitive"]


def make_learner(name: str, strategy: str, pos_weight: float):
    cost = strategy == "Cost-sensitive"
    if name == "Logistic Regression":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=3000,
                               class_weight="balanced" if cost else None),
        )
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced_subsample" if cost else None,
            n_jobs=-1, random_state=config.SEED,
        )
    if name == "XGBoost":
        return XGBClassifier(
            n_estimators=500, learning_rate=0.05, max_depth=5,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=1,
            reg_lambda=1.0, tree_method="hist", eval_metric="aucpr",
            scale_pos_weight=pos_weight if cost else 1.0,
            n_jobs=-1, random_state=config.SEED,
        )
    raise ValueError(name)


def fit_supervised(name, strategy, X, y):
    pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
    model = make_learner(name, strategy, pos_weight)
    if strategy == "SMOTE":
        X, y = SMOTE(sampling_strategy=config.SMOTE_RATIO,
                     random_state=config.SEED).fit_resample(X, y)
    model.fit(X, y)
    return model


def raw_score(model, X):
    return model.predict_proba(X)[:, 1]


def fit_isolation_forest(X):
    """Unsupervised: never sees a label. Fit on training payments only."""
    iso = IsolationForest(n_estimators=300, max_samples=4096, contamination="auto",
                          random_state=config.SEED, n_jobs=-1)
    iso.fit(X)
    return iso


def anomaly_score(iso, X):
    """Higher means more unusual."""
    return -iso.score_samples(X)


class PlattCalibrator:
    """Maps any score onto a real fraud probability.

    SMOTE and class weights push scores far above the true fraud rate, and
    DTRS expected losses only make sense with honest probabilities, so
    every model is calibrated on the validation period before any decision.
    """

    def __init__(self, logit_input: bool = True):
        self.logit_input = logit_input
        self.lr = LogisticRegression(max_iter=2000)

    def _t(self, s):
        s = np.asarray(s, dtype=float)
        if self.logit_input:
            s = np.clip(s, 1e-6, 1 - 1e-6)
            s = np.log(s / (1 - s))
        return s.reshape(-1, 1)

    def fit(self, s, y):
        self.lr.fit(self._t(s), y)
        return self

    def predict(self, s):
        return self.lr.predict_proba(self._t(s))[:, 1]
