"""End to end training run. The dashboard and the notebook both use this."""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd

from . import config, data, dtrs, evaluate, models


def _decision_block(name, p_val, p_test, val, test, costs):
    """Four decision policies for one model, tuned on validation, scored on test."""
    yv, av = val["Class"].values, val["Amount"].values
    yt, at = test["Class"].values, test["Amount"].values
    t_bin = dtrs.tune_binary_threshold(p_val, yv, av, costs)
    a_fix, b_fix = dtrs.tune_fixed_thresholds(p_val, yv, av, costs)
    policies = {
        "Binary @ 0.5": (dtrs.decide_binary(p_val, 0.5), dtrs.decide_binary(p_test, 0.5)),
        "Binary, cost-tuned": (dtrs.decide_binary(p_val, t_bin), dtrs.decide_binary(p_test, t_bin)),
        "Three-way, tuned global": (dtrs.decide_fixed(p_val, a_fix, b_fix), dtrs.decide_fixed(p_test, a_fix, b_fix)),
        "DTRS, amount-aware": (dtrs.decide(p_val, av, costs), dtrs.decide(p_test, at, costs)),
    }
    rows = []
    for pol, (dv, dt) in policies.items():
        sv = dtrs.outcome_summary(dv, yv, av, costs)
        st = dtrs.outcome_summary(dt, yt, at, costs)
        rows.append({"model": name, "policy": pol,
                     "val_cost": sv["total_cost"], **{f"test_{k}": v for k, v in st.items()}})
    params = {"binary_threshold": t_bin, "alpha_global": a_fix, "beta_global": b_fix}
    return rows, params


def run(costs: config.CostModel = config.DEFAULT_COSTS, verbose: bool = True) -> dict:
    t0 = time.time()
    log = print if verbose else (lambda *a, **k: None)
    config.ARTIFACT_DIR.mkdir(exist_ok=True)
    config.MODEL_DIR.mkdir(exist_ok=True)

    df = data.load()
    train, val, test = data.chrono_split(df)
    F = data.FEATURES
    Xtr, ytr = train[F].values, train["Class"].values
    Xv, yv = val[F].values, val["Class"].values
    Xt, yt = test[F].values, test["Class"].values
    log(f"Rows train/val/test: {len(train)}/{len(val)}/{len(test)}; "
        f"fraud {ytr.sum()}/{yv.sum()}/{yt.sum()}")

    # Unsupervised anomaly detector first, so the hybrid can use its score.
    iso = models.fit_isolation_forest(Xtr)
    an_tr, an_v, an_t = (models.anomaly_score(iso, X) for X in (Xtr, Xv, Xt))

    val_probs, test_probs, metric_rows, decision_rows, params = {}, {}, [], [], {}

    def register(name, family, strategy, s_val, s_test, logit_input=True, model=None):
        cal = models.PlattCalibrator(logit_input=logit_input).fit(s_val, yv)
        pv, pt = cal.predict(s_val), cal.predict(s_test)
        val_probs[name], test_probs[name] = pv, pt
        m_val = evaluate.classification_metrics(yv, pv)
        m_test = evaluate.classification_metrics(yt, pt)
        row = {"model": name, "family": family, "strategy": strategy}
        row.update({f"val_{k}": v for k, v in m_val.items()})
        row.update({f"test_{k}": v for k, v in m_test.items()})
        row["test_recall@0.1%fpr"] = evaluate.recall_at_fpr(yt, pt, 0.001)
        metric_rows.append(row)
        rows, prm = _decision_block(name, pv, pt, val, test, costs)
        decision_rows.extend(rows)
        params[name] = prm
        if model is not None:
            joblib.dump({"model": model, "calibrator": cal},
                        config.MODEL_DIR / f"{name.replace(' ', '_').replace('+', 'plus')}.joblib")
        log(f"  {name:<40} val PR-AUC {m_val['pr_auc']:.3f}  test PR-AUC {m_test['pr_auc']:.3f}"
            f"  ({time.time() - t0:.0f}s)")

    register("Isolation Forest", "Isolation Forest", "Unsupervised", an_v, an_t,
             logit_input=False, model=iso)

    for learner in models.LEARNERS:
        for strategy in models.STRATEGIES:
            name = f"{learner} ({strategy})"
            m = models.fit_supervised(learner, strategy, Xtr, ytr)
            register(name, learner, strategy, models.raw_score(m, Xv), models.raw_score(m, Xt), model=m)

    # Hybrid: cost-sensitive XGBoost with the anomaly score as an extra feature.
    Xtr_h, Xv_h, Xt_h = (np.column_stack([X, a]) for X, a in ((Xtr, an_tr), (Xv, an_v), (Xt, an_t)))
    hyb = models.fit_supervised("XGBoost", "Cost-sensitive", Xtr_h, ytr)
    register("XGBoost + Isolation Forest (hybrid)", "Hybrid", "Cost-sensitive",
             models.raw_score(hyb, Xv_h), models.raw_score(hyb, Xt_h), model=hyb)

    metrics = pd.DataFrame(metric_rows)
    decisions = pd.DataFrame(decision_rows)

    # Champion: lowest validation cost under amount-aware DTRS. We pick on the
    # money the bank loses, not on AUC, because the decision is the product.
    dtrs_val = decisions[decisions.policy == "DTRS, amount-aware"].set_index("model")["val_cost"]
    champion = dtrs_val.idxmin()
    log(f"Champion (lowest validation DTRS cost): {champion}")

    # Test predictions for the dashboard.
    out = test[["TxnId", "Time", "Hour", "Amount", "Class"]].copy()
    out["anomaly"] = an_t
    for k, v in test_probs.items():
        out[f"p::{k}"] = v
    out.to_parquet(config.ARTIFACT_DIR / "test_predictions.parquet", index=False)

    vout = val[["TxnId", "Amount", "Class"]].copy()
    for k, v in val_probs.items():
        vout[f"p::{k}"] = v
    vout.to_parquet(config.ARTIFACT_DIR / "val_predictions.parquet", index=False)

    metrics.to_csv(config.ARTIFACT_DIR / "model_metrics.csv", index=False)
    decisions.to_csv(config.ARTIFACT_DIR / "decision_results.csv", index=False)

    # Feature importance for the champion family's XGBoost and the hybrid.
    fi = {}
    for nm, mdl, cols in (("XGBoost (Cost-sensitive)", None, F),
                          ("XGBoost + Isolation Forest (hybrid)", hyb, F + ["AnomalyScore"])):
        if mdl is None:
            mdl = joblib.load(config.MODEL_DIR / "XGBoost_(Cost-sensitive).joblib")["model"]
        fi[nm] = dict(zip(cols, map(float, mdl.feature_importances_)))

    summary = {
        "champion": champion,
        "costs": costs.to_dict(),
        "params": params,
        "feature_importance": fi,
        "dataset": {
            "rows": int(len(df)), "fraud": int(df["Class"].sum()),
            "fraud_rate": float(df["Class"].mean()),
            "train": [int(len(train)), int(ytr.sum())],
            "val": [int(len(val)), int(yv.sum())],
            "test": [int(len(test)), int(yt.sum())],
            "split": "chronological 60/20/20",
        },
        "runtime_sec": round(time.time() - t0, 1),
    }
    (config.ARTIFACT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"Done in {summary['runtime_sec']}s")
    return summary
