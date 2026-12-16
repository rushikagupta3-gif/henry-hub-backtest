"""Tests for the significance tests, on data where we know what the answer should be."""
from statistics import NormalDist

import numpy as np
import pytest

from src import overfitting as of


def noise(n=200, seed=1):
    return np.random.default_rng(seed).normal(0, 0.1, n)


# --- permutation test ---------------------------------------------------------------

def test_perfect_foresight_gets_the_smallest_possible_p_value():
    returns = noise()
    assert of.permutation_test(np.sign(returns), returns, n=2000) == 1 / 2001


def test_being_wrong_every_week_gets_a_p_value_of_one():
    returns = noise()
    assert of.permutation_test(-np.sign(returns), returns, n=2000) == 1


def test_always_long_has_no_timing_to_test():
    # Every shuffle of an all-long position is identical to the original.
    assert of.permutation_test(np.ones(200), noise(), n=2000) == 1


def test_same_seed_same_answer():
    returns = noise()
    positions = np.sign(noise(seed=2))
    assert of.permutation_test(positions, returns, n=2000) == \
           of.permutation_test(positions, returns, n=2000)


def test_false_positive_rate_is_about_five_percent():
    # The defining property: on strategies with no skill, p < 0.05 about 5% of the time.
    # Fat-tailed returns on purpose, since that is what gas looks like.
    rng = np.random.default_rng(0)
    p_values = [
        of.permutation_test(rng.choice([-1, 1], 150), rng.standard_t(2, 150), n=300, seed=i)
        for i in range(600)
    ]
    assert 0.025 < np.mean(np.array(p_values) < 0.05) < 0.075


def test_detects_a_modest_real_signal():
    rng = np.random.default_rng(0)
    signal = rng.choice([-1, 1], 334)
    returns = 0.03 * signal + rng.normal(0, 0.1, 334)
    assert of.permutation_test(signal, returns, n=5000) < 0.001


# --- Bonferroni ---------------------------------------------------------------------

@pytest.mark.parametrize("p, n, expected", [(0.03, 1, 0.03), (0.03, 2, 0.06), (0.4, 5, 1.0)])
def test_bonferroni(p, n, expected):
    assert of.bonferroni(p, n) == pytest.approx(expected)


# --- deflated Sharpe ratio ----------------------------------------------------------

def test_deflated_sharpe_with_one_trial_matches_the_formula_by_hand():
    # +-1 around a mean of 0.1: skew is 0 and kurtosis is exactly 1,
    # so the variance term is 1 and the statistic is just sr * sqrt(T - 1).
    pnl = np.array([1.1, -0.9] * 50)
    sr = pnl.mean() / pnl.std(ddof=1)
    assert of.deflated_sharpe_ratio(pnl, 1) == pytest.approx(NormalDist().cdf(sr * np.sqrt(99)))


def test_deflated_sharpe_falls_as_we_try_more_things():
    pnl = noise() + 0.015
    values = [of.deflated_sharpe_ratio(pnl, n) for n in [1, 2, 5, 20, 100]]
    assert values == sorted(values, reverse=True)
    assert values[0] > values[-1]


def test_one_huge_winning_week_flatters_the_deflated_sharpe():
    pnl = 2 * noise(334)
    pnl = pnl - pnl.mean() + 0.015  # a small edge in an ordinary week...
    pnl[100] = 9.0                  # ...plus one enormous winning week
    adjusted = of.deflated_sharpe_ratio(pnl, 2)
    as_normal = of.deflated_sharpe_ratio(pnl, 2, assume_normal=True)
    assert adjusted > as_normal + 0.05


# --- best of N ----------------------------------------------------------------------

def test_the_best_of_more_coin_flips_looks_better():
    table = of.best_of_n_by_luck(noise(), n_values=(1, 5, 20), repeats=2000)
    best = table["median_best_sharpe"].tolist()
    assert best == sorted(best)
    assert abs(best[0]) < 0.1  # one coin flip: centred on zero
    assert best[-1] > 0.5      # best of twenty: looks like a strategy
