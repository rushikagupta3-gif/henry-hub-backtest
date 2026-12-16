"""Expanding-window walk-forward backtest.

Run:  python -m src.backtest      (after python -m src.features)

At every storage release t:
  1. train on the rows whose outcome was already public at t,
  2. predict the return over the coming week,
  3. go long $1 if the prediction is positive, short $1 if negative.

P&L is for a constant $1 position size (no compounding), net of transaction costs.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src import features as ft
from src.dataset import PROCESSED
from src.models import FEATURES, MODELS

RESULTS = Path(__file__).resolve().parents[1] / "results"
TRIALS = RESULTS / "trials.csv"

MIN_TRAIN = 260           # about five years of releases before the first prediction
COST_BPS = 20             # headline cost per $1 traded; going from +1 to -1 trades $2
COST_GRID = [0, 10, 20, 50]
DROP_GRID = [0, 1, 2, 5, 10]  # robustness: Sharpe without the k largest price moves
WEEKS_PER_YEAR = 52


# --- walk-forward -------------------------------------------------------------------

def training_rows(data, t):
    """Rows we are allowed to learn from at time t.

    This is the gap between train and test. A row from last week is in the past, but
    its *label* is a price change that has not finished, or that FRED has not posted.
    So the condition is on when the label became public, not on the row's date."""
    return data[data["label_available_at"] <= t]


def walk_forward(data, make_model, min_train=MIN_TRAIN):
    """Out-of-sample predictions, one per release, refitting from scratch each time.
    Rows without enough history to train on get NaN."""
    predictions = pd.Series(np.nan, index=data.index)
    for i, row in data.iterrows():
        train = training_rows(data, row["decision_time"])
        if len(train) < min_train:
            continue
        model = make_model()
        model.fit(train[FEATURES], train["log_return"])
        predictions[i] = model.predict(data.loc[[i], FEATURES])[0]
    return predictions


# --- accounting ---------------------------------------------------------------------

def weekly_pnl(positions, returns, cost_bps):
    """Net P&L per week for a $1 position size.

    positions: +1, -1 or 0, held over each week
    returns:   simple return of the price over that week
    We start flat, pay for every change in position, and pay to close at the end."""
    positions = np.asarray(positions, dtype=float)
    traded = np.abs(np.diff(positions, prepend=0.0))
    traded[-1] += abs(positions[-1])
    return positions * np.asarray(returns) - traded * cost_bps / 10_000


def sharpe_ratio(pnl):
    """Annualised mean / standard deviation of weekly P&L. No risk-free rate."""
    pnl = np.asarray(pnl)
    if pnl.std(ddof=1) == 0:
        return np.nan
    return pnl.mean() / pnl.std(ddof=1) * np.sqrt(WEEKS_PER_YEAR)


def max_drawdown(pnl):
    """Largest fall from a running peak of cumulative P&L, as a fraction of the $1
    position size. The curve starts at 0, so losing in week one counts."""
    curve = np.concatenate([[0.0], np.cumsum(pnl)])
    return (np.maximum.accumulate(curve) - curve).max()


def annual_turnover(positions):
    """Dollars traded per year per $1 of position size, including entry and exit."""
    positions = np.asarray(positions, dtype=float)
    traded = np.abs(np.diff(positions, prepend=0.0, append=0.0)).sum()
    return traded / len(positions) * WEEKS_PER_YEAR


def hit_rate(positions, returns):
    """Share of weeks with the direction right, before costs. Weeks where we had no
    position or the price did not move are neither hits nor misses."""
    outcome = np.asarray(positions) * np.asarray(returns)
    decided = outcome != 0
    return (outcome[decided] > 0).mean() if decided.any() else np.nan


def summarise(positions, returns, cost_bps):
    pnl = weekly_pnl(positions, returns, cost_bps)
    return {
        "sharpe": sharpe_ratio(pnl),
        "annual_return": pnl.mean() * WEEKS_PER_YEAR,
        "max_drawdown": max_drawdown(pnl),
        "annual_turnover": annual_turnover(positions),
        "hit_rate": hit_rate(positions, returns),
    }


def sharpe_without_largest_moves(pnl, returns, k):
    """Sharpe with the k weeks of largest absolute price change left out. A diagnostic
    for whether a result rests on a few spikes. (It uses hindsight to pick the weeks,
    so it is not a strategy.)"""
    keep = np.argsort(np.abs(returns))[:len(returns) - k]
    return sharpe_ratio(np.asarray(pnl)[keep])


# --- running it ---------------------------------------------------------------------

def load_data():
    features = pd.read_csv(PROCESSED / "features.csv")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    data = features.merge(labels, on="decision_time", validate="one_to_one")
    for column in ["decision_time", "label_available_at"]:
        data[column] = pd.to_datetime(data[column], utc=True)
    return data.sort_values("decision_time").reset_index(drop=True)


def trial_config(model):
    """Everything we could tune to get a different backtest result. Changing any
    of these and re-running counts as a new trial."""
    return json.dumps({
        "model": repr(model), "features": FEATURES, "min_train": MIN_TRAIN,
        "cost_bps": COST_BPS,
        "seasonal_years": ft.SEASONAL_YEARS, "norm_years": ft.NORM_YEARS,
        "weather_days": ft.WEATHER_DAYS, "momentum_days": ft.MOMENTUM_DAYS,
        "base_temp_f": ft.BASE_TEMP_F,
    }, sort_keys=True)


def log_trial(name, model, sharpe):
    """Append this configuration to the trial log, unless this exact configuration
    is already there. Stage 4 needs to know how many we tried."""
    config = trial_config(model)
    old = pd.read_csv(TRIALS) if TRIALS.exists() else pd.DataFrame(columns=["config"])
    if config in set(old["config"]):
        return
    new = pd.DataFrame([{
        "first_run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "name": name, "config": config,
        "cost_bps": COST_BPS, "net_sharpe": round(sharpe, 3),
    }])
    pd.concat([old, new], ignore_index=True).to_csv(TRIALS, index=False)


def main():
    RESULTS.mkdir(exist_ok=True)
    data = load_data()

    predictions = {name: walk_forward(data, make) for name, make in MODELS.items()}
    # Every strategy is scored on the same weeks: those where the models can predict.
    test = predictions["ridge"].notna()
    oos = data[test]
    returns = (oos["exit_price"] / oos["entry_price"] - 1).to_numpy()

    positions = {name: np.sign(p[test].to_numpy()) for name, p in predictions.items()}
    positions["momentum"] = np.sign(oos["momentum_4w"].to_numpy())
    positions["buy_and_hold"] = np.ones(len(oos))

    metrics = pd.DataFrame(
        {name: summarise(pos, returns, COST_BPS) for name, pos in positions.items()}).T
    costs = pd.DataFrame(
        {bps: {name: summarise(pos, returns, bps)["sharpe"] for name, pos in positions.items()}
         for bps in COST_GRID})
    costs.columns = [f"{bps} bps" for bps in COST_GRID]

    spikes = pd.DataFrame(
        {f"drop {k}": {name: sharpe_without_largest_moves(
            weekly_pnl(pos, returns, COST_BPS), returns, k) for name, pos in positions.items()}
         for k in DROP_GRID})

    for name, make in MODELS.items():
        log_trial(name, make(), metrics.loc[name, "sharpe"])

    weekly = pd.DataFrame({"entry_date": oos["entry_date"].to_numpy(),
                           "exit_date": oos["exit_date"].to_numpy(), "price_return": returns})
    for name, pos in positions.items():
        weekly[f"{name}_position"] = pos.astype(int)
        weekly[f"{name}_pnl"] = weekly_pnl(pos, returns, COST_BPS)

    weekly.to_csv(RESULTS / "weekly_pnl.csv", index=False)
    metrics.round(3).to_csv(RESULTS / "metrics.csv", index_label="strategy")
    costs.round(3).to_csv(RESULTS / "sharpe_by_cost.csv", index_label="strategy")
    spikes.round(3).to_csv(RESULTS / "sharpe_without_spikes.csv", index_label="strategy")

    print(f"out of sample: {len(oos)} weeks, {weekly.entry_date.iloc[0]} to {weekly.exit_date.iloc[-1]}")
    print(f"\nnet of {COST_BPS} bps per $1 traded\n{metrics.round(2).to_string()}")
    print(f"\nSharpe at different costs\n{costs.round(2).to_string()}")
    print(f"\nSharpe without the k largest price moves\n{spikes.round(2).to_string()}")


if __name__ == "__main__":
    main()
