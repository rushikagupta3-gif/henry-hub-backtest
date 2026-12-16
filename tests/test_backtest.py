"""Tests for the walk-forward timing and the P&L accounting. No real data needed,
except one check at the bottom."""
import numpy as np
import pandas as pd
import pytest

from src import backtest as bt
from src.dataset import PROCESSED
from src.models import FEATURES, MODELS


# --- accounting, on examples small enough to do by hand -----------------------------

def test_pnl_without_costs_is_position_times_return():
    pnl = bt.weekly_pnl([1, -1, 0], [0.10, 0.05, 0.20], cost_bps=0)
    assert pnl == pytest.approx([0.10, -0.05, 0])


def test_entering_is_charged_once_and_holding_is_free():
    pnl = bt.weekly_pnl([1, 1, 1], [0, 0, 0], cost_bps=10)
    assert pnl == pytest.approx([-0.001, 0, -0.001])  # open, hold, close


def test_flipping_from_long_to_short_trades_two_dollars():
    pnl = bt.weekly_pnl([1, -1, -1], [0, 0, 0], cost_bps=10)
    assert pnl == pytest.approx([-0.001, -0.002, -0.001])


def test_going_flat_in_the_last_week_is_not_charged_twice():
    pnl = bt.weekly_pnl([1, 1, 0], [0, 0, 0], cost_bps=10)
    assert pnl == pytest.approx([-0.001, 0, -0.001])


def test_a_short_loses_when_the_price_rises():
    assert bt.weekly_pnl([-1], [0.30], cost_bps=0) == pytest.approx([-0.30])


def test_max_drawdown():
    # cumulative: 0, .10, .30, .05, -.10, .40  -> peak .30, trough -.10
    assert bt.max_drawdown([0.10, 0.20, -0.25, -0.15, 0.50]) == pytest.approx(0.40)


def test_max_drawdown_counts_a_loss_in_the_first_week():
    assert bt.max_drawdown([-0.20, 0.50]) == pytest.approx(0.20)


def test_max_drawdown_of_a_strategy_that_never_loses_is_zero():
    assert bt.max_drawdown([0.1, 0.1, 0.1]) == 0


def test_sharpe_ratio():
    pnl = [0.01, 0.03]  # mean .02, sample std .01414
    assert bt.sharpe_ratio(pnl) == pytest.approx(0.02 / np.std(pnl, ddof=1) * np.sqrt(52))


def test_turnover():
    # open 1, flip 2, hold 0, close 1 = $4 over 3 weeks
    assert bt.annual_turnover([1, -1, -1]) == pytest.approx(4 / 3 * 52)


def test_hit_rate_ignores_flat_weeks_and_unchanged_prices():
    positions = [1, -1, 1, 0, 1]
    returns = [0.1, -0.1, -0.1, 0.1, 0.0]  # hit, hit, miss, no position, no move
    assert bt.hit_rate(positions, returns) == pytest.approx(2 / 3)


def test_sharpe_without_largest_moves_drops_by_absolute_size():
    returns = np.array([0.01, -5.0, 0.02, 9.0, 0.03])
    pnl = np.array([1.0, 2.0, 3.0, 4.0, 6.0])
    assert bt.sharpe_without_largest_moves(pnl, returns, 2) == bt.sharpe_ratio([1.0, 3.0, 6.0])
    assert bt.sharpe_without_largest_moves(pnl, returns, 0) == pytest.approx(bt.sharpe_ratio(pnl))


# --- the trial log ------------------------------------------------------------------

def test_rerunning_the_same_configuration_is_not_a_new_trial(tmp_path, monkeypatch):
    monkeypatch.setattr(bt, "TRIALS", tmp_path / "trials.csv")
    bt.log_trial("ridge", MODELS["ridge"](), 0.5)
    bt.log_trial("ridge", MODELS["ridge"](), 0.5)
    assert len(pd.read_csv(bt.TRIALS)) == 1


@pytest.mark.parametrize("module, setting, value", [
    (bt, "COST_BPS", 5), (bt, "MIN_TRAIN", 200),
    (bt.ft, "SEASONAL_YEARS", 3), (bt.ft, "NORM_YEARS", 15),
    (bt.ft, "WEATHER_DAYS", 14), (bt.ft, "MOMENTUM_DAYS", 56), (bt.ft, "BASE_TEMP_F", 60),
])
def test_changing_any_setting_is_a_new_trial(tmp_path, monkeypatch, module, setting, value):
    monkeypatch.setattr(bt, "TRIALS", tmp_path / "trials.csv")
    bt.log_trial("ridge", MODELS["ridge"](), 0.5)
    monkeypatch.setattr(module, setting, value)
    bt.log_trial("ridge", MODELS["ridge"](), 0.9)
    assert len(pd.read_csv(bt.TRIALS)) == 2


# --- the gap between train and test -------------------------------------------------

def synthetic_data(n=120, signal=0.0):
    rng = np.random.default_rng(0)
    decision = pd.date_range("2015-01-01 15:30", periods=n, freq="7D", tz="UTC")
    data = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    data["decision_time"] = decision
    data["label_available_at"] = decision + pd.Timedelta(days=13, hours=12)
    data["log_return"] = signal * data[FEATURES[0]] + rng.normal(0, 0.05, n)
    return data


def test_last_weeks_row_is_excluded_because_its_label_is_not_public():
    data = synthetic_data()
    t = data["decision_time"].iloc[50]
    train = bt.training_rows(data, t)
    assert train.index.max() == 48  # row 49 is in the past, but its outcome is not known


def test_a_label_becomes_usable_at_exactly_its_availability_time():
    data = synthetic_data()
    t = data["label_available_at"].iloc[49]
    assert 49 in bt.training_rows(data, t).index
    assert 49 not in bt.training_rows(data, t - pd.Timedelta(seconds=1)).index


def test_no_prediction_until_there_is_enough_history():
    predictions = bt.walk_forward(synthetic_data(), MODELS["ridge"], min_train=60)
    assert predictions[:61].isna().all()  # row 61 is the first with 60 known labels
    assert predictions[61:].notna().all()


@pytest.mark.parametrize("name", MODELS)
def test_changing_the_future_does_not_change_past_predictions(name):
    data = synthetic_data()
    cut = 90
    t = data["decision_time"].iloc[cut]
    before = bt.walk_forward(data, MODELS[name], min_train=60)

    scrambled = data.copy()
    scrambled.loc[scrambled["label_available_at"] > t, "log_return"] = 999.0
    scrambled.loc[scrambled["decision_time"] > t, FEATURES] = -999.0
    after = bt.walk_forward(scrambled, MODELS[name], min_train=60)

    pd.testing.assert_series_equal(before[:cut + 1], after[:cut + 1])
    assert not before.equals(after)


@pytest.mark.parametrize("name", MODELS)
def test_the_backtest_can_find_a_signal_that_is_really_there(name):
    # If a null result comes out of the real data, we want to know it isn't
    # because the machinery is broken.
    data = synthetic_data(n=200, signal=0.10)
    predictions = bt.walk_forward(data, MODELS[name], min_train=100)
    ok = predictions.notna()
    assert bt.hit_rate(np.sign(predictions[ok]), data.loc[ok, "log_return"]) > 0.8


@pytest.mark.skipif(not (PROCESSED / "features.csv").exists(),
                    reason="run `python -m src.features` first")
def test_real_the_previous_release_is_never_in_the_training_set():
    data = bt.load_data()
    for i in range(1, len(data)):
        train = bt.training_rows(data, data["decision_time"].iloc[i])
        assert i - 1 not in train.index
        assert i not in train.index
