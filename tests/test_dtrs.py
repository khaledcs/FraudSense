import numpy as np

from fraudsense import dtrs
from fraudsense.config import CostModel


def test_threshold_rule_matches_min_expected_loss():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 5000)
    amount = rng.lognormal(3, 1.5, 5000)
    c = CostModel()
    assert (dtrs.decide(p, amount, c) == dtrs.decide_by_thresholds(p, amount, c)).mean() > 0.999


def test_thresholds_fall_as_amount_rises():
    c = CostModel()
    a_small, b_small, _ = dtrs.thresholds(np.array([5.0]), c)
    a_big, b_big, _ = dtrs.thresholds(np.array([2000.0]), c)
    assert a_big[0] < a_small[0]
    assert b_big[0] < b_small[0]
    assert a_small[0] > b_small[0]


def test_collapses_to_two_way_when_review_is_too_expensive():
    c = CostModel(review_cost=100.0)
    alpha, beta, gamma = dtrs.thresholds(np.array([50.0]), c)
    assert np.isclose(alpha, beta).all() and np.isclose(alpha, gamma).all()
    p = np.linspace(0, 1, 201)
    acts = dtrs.decide(p, np.full_like(p, 50.0), c)
    assert (acts != dtrs.REVIEW).all()


def test_realised_cost_by_outcome():
    c = CostModel()
    y = np.array([1, 0, 1, 0, 1, 0])
    amt = np.array([100.0] * 6)
    acts = np.array([dtrs.APPROVE, dtrs.APPROVE, dtrs.REVIEW, dtrs.REVIEW, dtrs.BLOCK, dtrs.BLOCK])
    cost = dtrs.realised_cost(acts, y, amt, c)
    assert np.allclose(cost, [120, 0, 10, 7, 0, 30])
