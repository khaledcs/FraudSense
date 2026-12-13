"""Central settings for the FraudSense pipeline.

All money is in euros, because the ULB credit card dataset comes from
European cardholders. The business costs below are assumptions for a
mid-sized card issuer. Change them here or live in the dashboard.
"""
from dataclasses import dataclass, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_PATH = DATA_DIR / "creditcard.csv"
DATA_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
ARTIFACT_DIR = ROOT / "artifacts"
MODEL_DIR = ROOT / "models"

SEED = 42

# Chronological split: oldest 60% train, next 20% validation, newest 20% test.
TRAIN_FRAC = 0.60
VAL_FRAC = 0.20

# SMOTE grows the fraud class to this share of the legit class (not 1:1,
# which mostly teaches the model to over-flag).
SMOTE_RATIO = 0.10


@dataclass
class CostModel:
    """What each outcome costs the bank, in euros.

    Three actions (the three DTRS regions):
      approve  -> negative region, the payment goes through
      review   -> boundary region, step-up check (OTP, call, analyst look)
      block    -> positive region, the card payment is declined
    """
    fraud_handling_fee: float = 20.0   # chargeback admin on top of the lost amount
    false_block_cost: float = 30.0     # angry customer, call centre time, churn risk
    review_cost: float = 5.0           # analyst time or OTP cost per reviewed payment
    review_friction: float = 2.0       # small annoyance for a genuine customer
    review_leakage: float = 0.05       # share of a fraud's amount still lost when reviewed

    def to_dict(self):
        return asdict(self)


DEFAULT_COSTS = CostModel()
