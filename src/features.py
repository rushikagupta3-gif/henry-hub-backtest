"""Turn the point-in-time tables into model features.

Run:  python -m src.features      (after python -m src.dataset)
Writes data/processed/features.csv: one row per storage release.

Every feature function has the same shape: it takes a decision time t, keeps only
the rows that were public at t, and returns (value, available_at), where available_at
is the latest timestamp among all the rows it used.

The window lengths below were fixed before looking at any backtest result.
If we try other values later, each one is a new trial for the Stage 4 log.
"""
import numpy as np
import pandas as pd

from src.dataset import PROCESSED, as_of

SEASONAL_YEARS = 5   # "normal" storage flow = same week in the previous 5 years (EIA's convention)
NORM_YEARS = 10      # "normal" weather = same 7 days in the previous 10 years
WEATHER_DAYS = 7     # weather signal = the most recent week we can see
MOMENTUM_DAYS = 28   # momentum = price change over the last four weeks
BASE_TEMP_F = 65     # standard base temperature for US degree days


def storage_surprise(storage, t):
    """This week's flow minus the average flow for the same week in past years.
    Positive = more gas went into storage (or less came out) than is normal."""
    known = as_of(storage, t).dropna(subset=["flow_bcf"]).set_index("week_ending")
    this_week = known.index[-1]

    used = [this_week]
    for k in range(1, SEASONAL_YEARS + 1):  # k starts at 1: the current year is never included
        target = this_week - pd.DateOffset(years=k)
        gap = abs(known.index - target)
        if gap.min() > pd.Timedelta(days=3):
            raise ValueError(f"no storage week near {target.date()}")
        used.append(known.index[gap.argmin()])

    flows = known.loc[used, "flow_bcf"]
    surprise = flows.iloc[0] - flows.iloc[1:].mean()
    return surprise, known.loc[used, "available_at"].max()


def daily_degree_days(weather):
    """HDD and CDD per day, averaged over the cities.

    Degree days are computed per city and THEN averaged. The other order is wrong:
    a freezing Chicago and a hot Houston would average out to "no demand"."""
    mean_temp = (weather["tmax"] + weather["tmin"]) / 2
    per_city = pd.DataFrame({
        "date": weather["date"],
        "hdd": (BASE_TEMP_F - mean_temp).clip(lower=0),  # heating demand
        "cdd": (mean_temp - BASE_TEMP_F).clip(lower=0),  # cooling demand (power burn)
        "available_at": weather["available_at"],
    })
    return per_city.groupby("date").agg(
        {"hdd": "mean", "cdd": "mean", "available_at": "max"}).reset_index()


def degree_day_anomalies(degree_days, t):
    """HDD and CDD over the latest visible week, minus the average of the same
    calendar week in the previous 10 years."""
    known = as_of(degree_days, t).set_index("date")
    last_day = known.index[-1]

    windows = []
    for k in range(NORM_YEARS + 1):  # k = 0 is this year, k = 1..10 build the norm
        end = last_day - pd.DateOffset(years=k)
        window = known.loc[end - pd.Timedelta(days=WEATHER_DAYS - 1):end]
        if len(window) != WEATHER_DAYS:
            raise ValueError(f"incomplete weather for the week ending {end.date()}")
        windows.append(window)

    totals = pd.DataFrame([w[["hdd", "cdd"]].sum() for w in windows])
    anomaly = totals.iloc[0] - totals.iloc[1:].mean()
    available_at = max(w["available_at"].max() for w in windows)
    return anomaly["hdd"], anomaly["cdd"], available_at


def momentum(prices, t):
    """Log price change over the four weeks up to the newest price we can see."""
    known = as_of(prices, t)
    newest = known.iloc[-1]
    start = known[known["date"] <= newest["date"] - pd.Timedelta(days=MOMENTUM_DAYS)].iloc[-1]
    value = np.log(newest["price"] / start["price"])
    return value, max(newest["available_at"], start["available_at"])


def build_features(decision_times, storage, prices, weather):
    # Safe to compute once up front: each day's degree days use only that day's readings.
    degree_days = daily_degree_days(weather)
    rows = []
    for t in decision_times:
        surprise, storage_at = storage_surprise(storage, t)
        hdd, cdd, weather_at = degree_day_anomalies(degree_days, t)
        mom, price_at = momentum(prices, t)
        rows.append({
            "decision_time": t,
            "storage_surprise": surprise, "storage_surprise_available_at": storage_at,
            "hdd_anomaly": hdd, "cdd_anomaly": cdd, "weather_available_at": weather_at,
            "momentum_4w": mom, "momentum_available_at": price_at,
        })
    return pd.DataFrame(rows)


def load(name):
    table = pd.read_csv(PROCESSED / f"{name}.csv")
    for column in ["available_at", "decision_time"]:
        if column in table:
            table[column] = pd.to_datetime(table[column], utc=True)
    for column in ["date", "week_ending"]:
        if column in table:
            table[column] = pd.to_datetime(table[column])
    return table


def main():
    features = build_features(load("decisions")["decision_time"],
                              load("storage"), load("prices"), load("weather"))
    features.to_csv(PROCESSED / "features.csv", index=False)
    print(f"features   {len(features):6} rows")


if __name__ == "__main__":
    main()
