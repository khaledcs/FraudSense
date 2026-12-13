"""Decision-theoretic rough sets (DTRS) for fraud decisions.

Yao's three-way decision model gives three regions:
  POS (block)   : evidence strong enough to call it fraud
  BND (review)  : not sure either way, so ask for more evidence
  NEG (approve) : evidence strong enough to call it genuine

Each action has a loss under each true state. The action with the lowest
expected loss wins, and that rule is the same as comparing the fraud
probability p against two thresholds, alpha and beta.

Losses here depend on the payment amount: missing a 2,000 euro fraud hurts far
more than missing a 2 euro one, while a false block costs about the same
either way. So big payments get lower thresholds automatically.
"""
from __future__ import annotations

import numpy as np

from .config import CostModel

ACTIONS = np.array(["Approve", "Review", "Block"])
APPROVE, REVIEW, BLOCK = 0, 1, 2


def loss_matrix(amount, c: CostModel):
    """Return the six losses as arrays the same shape as amount.

    Naming follows Yao: lambda_{action, state}, with P = block, B = review,
    N = approve, and state P = fraud, N = genuine.
    """
    a = np.asarray(amount, dtype=float)
    z = np.zeros_like(a)
    return {
        "PP": z,                                       # block a fraud
        "PN": z + c.false_block_cost,                  # block a genuine customer
        "BP": z + c.review_cost + c.review_leakage * a,  # review a fraud
        "BN": z + c.review_cost + c.review_friction,   # review a genuine customer
        "NP": a + c.fraud_handling_fee,                # approve a fraud
        "NN": z,                                       # approve a genuine customer
    }


def thresholds(amount, c: CostModel):
    """alpha (block above), beta (approve below) and the two-way gamma."""
    L = loss_matrix(amount, c)
    alpha = (L["PN"] - L["BN"]) / ((L["PN"] - L["BN"]) + (L["BP"] - L["PP"]))
    beta = (L["BN"] - L["NN"]) / ((L["BN"] - L["NN"]) + (L["NP"] - L["BP"]))
    gamma = (L["PN"] - L["NN"]) / ((L["PN"] - L["NN"]) + (L["NP"] - L["PP"]))
    # When alpha <= beta the boundary region is empty and DTRS collapses to a
    # two-way decision at gamma.
    three_way = alpha > beta
    alpha = np.where(three_way, alpha, gamma)
    beta = np.where(three_way, beta, gamma)
    return alpha, beta, gamma


def expected_losses(p, amount, c: CostModel):
    """Matrix of shape (n, 3): expected loss of approve, review, block."""
    p = np.asarray(p, dtype=float)
    L = loss_matrix(amount, c)
    approve = p * L["NP"] + (1 - p) * L["NN"]
    review = p * L["BP"] + (1 - p) * L["BN"]
    block = p * L["PP"] + (1 - p) * L["PN"]
    return np.column_stack([approve, review, block])


def decide(p, amount, c: CostModel):
    """Minimum expected loss decision for each payment (0, 1 or 2)."""
    return expected_losses(p, amount, c).argmin(axis=1)


def decide_by_thresholds(p, amount, c: CostModel):
    """Same decision written as threshold rules; used to check decide()."""
    alpha, beta, _ = thresholds(amount, c)
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, REVIEW)
    out[p >= alpha] = BLOCK
    out[p <= beta] = APPROVE
    return out


def decide_fixed(p, alpha: float, beta: float):
    """Global thresholds, the same for every payment (used for tuning baselines)."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, REVIEW)
    out[p >= alpha] = BLOCK
    out[p < beta] = APPROVE
    return out


def decide_binary(p, threshold: float):
    """Classic two-way rule: block above the threshold, approve otherwise."""
    return np.where(np.asarray(p) >= threshold, BLOCK, APPROVE)


def realised_cost(actions, y, amount, c: CostModel):
    """Actual cost per payment once we know the truth."""
    actions = np.asarray(actions)
    y = np.asarray(y).astype(bool)
    L = loss_matrix(amount, c)
    cost = np.zeros(len(actions))
    for act, key in ((APPROVE, "N"), (REVIEW, "B"), (BLOCK, "P")):
        m = actions == act
        cost[m & y] = L[key + "P"][m & y]
        cost[m & ~y] = L[key + "N"][m & ~y]
    return cost


def outcome_summary(actions, y, amount, c: CostModel) -> dict:
    """Business view of a set of decisions."""
    actions = np.asarray(actions)
    y = np.asarray(y).astype(bool)
    amount = np.asarray(amount, dtype=float)
    cost = realised_cost(actions, y, amount, c)
    fraud_amt = amount[y].sum()
    stopped = (actions != APPROVE) & y
    n_legit = max((~y).sum(), 1)
    n_fraud = max(y.sum(), 1)
    return {
        "total_cost": float(cost.sum()),
        "fraud_loss": float(cost[y].sum()),
        "customer_cost": float(cost[~y].sum()),
        "fraud_caught_rate": float(stopped.sum() / n_fraud),
        "fraud_blocked_rate": float(((actions == BLOCK) & y).sum() / n_fraud),
        "fraud_amount_stopped": float(amount[stopped].sum()),
        "fraud_amount_total": float(fraud_amt),
        "fraud_amount_stopped_rate": float(amount[stopped].sum() / fraud_amt) if fraud_amt else 0.0,
        "false_block_rate": float(((actions == BLOCK) & ~y).sum() / n_legit),
        "review_rate": float((actions == REVIEW).mean()),
        "genuine_disturbed": int(((actions != APPROVE) & ~y).sum()),
        "genuine_disturbed_rate": float(((actions != APPROVE) & ~y).sum() / n_legit),
        "n_block": int((actions == BLOCK).sum()),
        "n_review": int((actions == REVIEW).sum()),
        "n_approve": int((actions == APPROVE).sum()),
    }


def tune_fixed_thresholds(p, y, amount, c: CostModel, grid=None):
    """Grid search one global (alpha, beta) pair on validation data."""
    if grid is None:
        grid = np.unique(np.concatenate([np.linspace(0.01, 0.99, 50), np.geomspace(1e-4, 0.01, 12)]))
    best = (np.inf, 0.5, 0.5)
    for a in grid:
        for b in grid[grid <= a]:
            cost = realised_cost(decide_fixed(p, a, b), y, amount, c).sum()
            if cost < best[0]:
                best = (cost, float(a), float(b))
    return best[1], best[2]


def tune_binary_threshold(p, y, amount, c: CostModel, grid=None):
    if grid is None:
        grid = np.unique(np.concatenate([np.linspace(0.01, 0.99, 99), np.geomspace(1e-4, 0.01, 20)]))
    costs = [realised_cost(decide_binary(p, t), y, amount, c).sum() for t in grid]
    return float(grid[int(np.argmin(costs))])
