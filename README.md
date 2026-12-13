# FraudSense: Banking Fraud Detection and Risk Analytics

FraudSense flags fraudulent card payments and decides what to do with each one: **approve**, **send to review**, or **block**. It compares Logistic Regression, Random Forest, XGBoost and Isolation Forest, handles the extreme class imbalance with SMOTE and cost-sensitive learning, and makes the final call with **DTRS (decision-theoretic rough set) three-way decisions**, so the system weighs fraud losses, false positives and customer experience in euros instead of chasing a single accuracy number.

A Streamlit dashboard lets you change the business costs and watch every decision, threshold and total cost update live.

![Overview](docs/screenshots/overview.png)

## What's inside

| Piece | What it does |
| --- | --- |
| `fraudsense/data.py` | Loads the data, adds `Hour` and `LogAmount`, and splits it in time order (60/20/20) |
| `fraudsense/models.py` | Three learners x three imbalance strategies, Isolation Forest, and Platt calibration |
| `fraudsense/dtrs.py` | Amount-aware loss matrix, α/β/γ thresholds, three-way decisions, cost accounting |
| `fraudsense/pipeline.py` | Trains everything, tunes on validation, scores the test period, writes `artifacts/` |
| `app.py` | Streamlit dashboard (6 tabs) |
| `notebooks/FraudSense.ipynb` | Executed walkthrough of the whole pipeline |
| `tests/test_dtrs.py` | Checks that the threshold rule equals the minimum expected loss rule, and more |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py   # 144 MB, ULB credit card dataset
python train.py                   # about 3 minutes on a laptop
streamlit run app.py
```

The `artifacts/` folder already holds the results of a full run, so the dashboard opens straight after installing the requirements. You only need the data and `train.py` to retrain or to change the models.

## Data

The [ULB credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 payments by European cardholders over two days in September 2013, of which 492 (0.173%) are fraud. V1 to V28 are PCA components the bank released for privacy, plus `Time` and `Amount`.

The split is **chronological**: the model trains on the oldest 60%, is calibrated and tuned on the next 20%, and is scored once on the newest 20%. Fraud patterns drift, so a random split would flatter the results.

| Split | Payments | Fraud |
| --- | --- | --- |
| Train | 170,884 | 360 |
| Validation | 56,961 | 57 |
| Test | 56,962 | 75 |

## Method

**Models.** Logistic Regression, Random Forest and XGBoost are each trained three ways: a plain baseline, SMOTE (fraud raised to 10% of genuine payments, only on the training data), and cost-sensitive (class weights for LR and RF, `scale_pos_weight` for XGBoost). Isolation Forest is trained without labels as an anomaly detector, and a hybrid feeds its anomaly score into cost-sensitive XGBoost.

**Calibration.** SMOTE and class weights push scores well above the real fraud rate. Expected loss needs honest probabilities, so every model is Platt-calibrated on the validation period.

**DTRS three-way decisions.** Each payment of amount *a* gets its own loss matrix (defaults below, all adjustable in the dashboard):

| Action | Loss if fraud | Loss if genuine |
| --- | --- | --- |
| Block (POS region) | 0 | €30 customer friction |
| Review (boundary region) | €5 + 5% of *a* | €5 + €2 friction |
| Approve (NEG region) | *a* + €20 chargeback fee | 0 |

Yao's formulas turn that matrix into two thresholds: block when p ≥ α, approve when p ≤ β, review in between.

```
α = (λPN − λBN) / ((λPN − λBN) + (λBP − λPP))
β = (λBN − λNN) / ((λBN − λNN) + (λNP − λBP))
```

Because missing a large fraud costs more, both thresholds fall as the amount rises. A €120 payment is blocked from p ≈ 0.68 and approved below p ≈ 0.05, while a €2,000 payment needs far less evidence. If review costs too much to be worth it, α drops to meet β and the rule collapses to a normal two-way decision.

**Champion selection.** The champion is the model with the **lowest validation cost under DTRS**, not the highest AUC, because the decision is what costs the bank money.

## Results (test period, never used for any choice)

| Model | PR-AUC | ROC-AUC | Recall at 0.1% FPR | DTRS cost, val | DTRS cost, test |
| --- | --- | --- | --- | --- | --- |
| **Random Forest (Cost-sensitive)**, champion | 0.823 | 0.952 | 82.7% | €4,229 | €3,472 |
| XGBoost + Isolation Forest (hybrid) | 0.795 | 0.973 | 78.7% | €4,343 | €3,358 |
| XGBoost (SMOTE) | 0.783 | 0.970 | 78.7% | €4,406 | €3,068 |
| Random Forest (SMOTE) | 0.814 | 0.974 | 81.3% | €4,532 | €2,653 |
| Logistic Regression (SMOTE) | 0.726 | 0.981 | 77.3% | €4,667 | €3,741 |
| XGBoost (Cost-sensitive) | 0.796 | 0.970 | 80.0% | €5,031 | €3,356 |
| XGBoost (Baseline) | 0.802 | 0.979 | 81.3% | €5,296 | €3,370 |
| Random Forest (Baseline) | 0.792 | 0.944 | 78.7% | €5,334 | €3,788 |
| Logistic Regression (Cost-sensitive) | 0.780 | 0.983 | 80.0% | €5,458 | €3,309 |
| Logistic Regression (Baseline) | 0.694 | 0.973 | 77.3% | €5,610 | €3,908 |
| Isolation Forest (unsupervised) | 0.074 | 0.953 | 0.0% | €14,113 | €9,714 |

Approving every payment would cost **€9,229** on the test period. The champion with DTRS cuts that to **€3,472**, stopping 68.9% of the fraud value (58 of 75 fraud payments) while disturbing 78 of 56,887 genuine customers, almost all through a cheap review rather than a block.

Averaged across the ten supervised models, the four decision policies compare like this on the test period:

| Policy | Avg. cost | Fraud value stopped | Genuine customers disturbed |
| --- | --- | --- | --- |
| Binary at 0.5 | €4,478 | 50.8% | 6 |
| Binary, cost-tuned threshold | €3,508 | 64.3% | 12 |
| Three-way, one tuned global α/β | €3,482 | 64.7% | 25 |
| **DTRS, amount-aware** | **€3,402** | **68.6%** | 59 |

### What the results say

- **Imbalance handling matters most for linear models.** SMOTE and class weights lift Logistic Regression's PR-AUC from 0.69 to 0.73 and 0.78. Tree models gain less because they already cope with imbalance.
- **ROC-AUC hides the differences.** Every supervised model scores above 0.94, while PR-AUC ranges from 0.69 to 0.82.
- **Isolation Forest alone is a weak detector here.** It separates fraud reasonably (ROC-AUC 0.95) but its most extreme anomalies are unusual genuine payments, so its precision at the top is poor. As an extra feature for XGBoost it adds nothing measurable on this data.
- **The 0.5 threshold is the biggest single mistake.** Simply tuning the threshold on cost saves about €970 per test period on average.
- **Amount-aware DTRS stops the most fraud value at the lowest average cost**, by reviewing more borderline, high-value payments. It's the cheapest policy for 5 of the 10 models, not all of them, so I treat it as a consistent edge rather than a guaranteed win.

## Dashboard

| Tab | What you can do |
| --- | --- |
| Overview | Headline KPIs, fraud rate by hour, amount profile, cost of each policy |
| Model comparison | Metrics table, PR-AUC by strategy, precision-recall curves, feature importance |
| DTRS decision lab | Loss matrix and α/β for any amount, threshold curves, policy comparison, fraud-vs-friction trade-off |
| Transaction risk scoring | Risk queue ranked by expected loss, and a what-if tool for any single payment |
| Anomaly explorer | Isolation Forest score distributions and flag rates |
| About | Data, method and limitations |

All costs live in the sidebar. Change any of them and the thresholds, decisions and totals recompute.

![DTRS lab](docs/screenshots/dtrs_lab.png)
![Risk queue](docs/screenshots/risk_queue.png)

## Limitations

- Only 57 fraud cases fall in validation and 75 in test, so cost figures can move with a handful of payments. A longer dataset with walk-forward retraining would firm this up.
- The costs are reasonable assumptions, not a real bank's numbers.
- V1 to V28 are anonymised, so individual decisions can't be explained in business terms.
- Two days of data can't show weekly or seasonal drift.

## Tests

```bash
pytest -q
```

*For research and learning only. Not a production fraud system.*
