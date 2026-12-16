"""Build the point-in-time dataset from the cached raw files.

Run:  python -m src.dataset

Outputs in data/processed/:
  storage.csv, prices.csv, weather.csv  -- full histories, every row has `available_at`
  decisions.csv  -- one row per storage release: what we knew at that moment
  labels.csv     -- what happened next. Kept in a separate file so that
                    feature code never has the outcome in scope by accident.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import release_calendar as cal
from src.download import RAW, STATIONS, WEATHER_END

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
EVENTS_CSV = ROOT / "reference" / "eia_events.csv"
SNAPSHOTS_CSV = ROOT / "reference" / "fred_snapshots.csv"

FIRST_PRINT_START = pd.Timestamp("2015-06-19")  # first week in EIA's revisions file
FIRST_DECISION_WEEK = pd.Timestamp("2015-06-26")  # first week whose change uses two first prints
SAMPLE_END = pd.Timestamp(WEATHER_END, tz="UTC")


def as_of(table, t):
    """The rows of `table` that were public at time t. This is the only way
    later stages should look at history."""
    return table[table["available_at"] <= t]


def build_prices(raw, snapshots):
    """raw: FRED csv with columns observation_date, DHHNGSP.
    snapshots: what FRED showed on past dates (columns vintage_date, last_price_date).

    A price is available at the LATER of (a) the Wednesday rule and (b) the end of the
    first recorded day on which FRED had actually posted it."""
    out = pd.DataFrame({
        "date": pd.to_datetime(raw["observation_date"]),
        "price": pd.to_numeric(raw["DHHNGSP"], errors="coerce"),
    }).dropna()  # blank = no price that day; we do not forward-fill
    out = out.sort_values("date").reset_index(drop=True)
    out["available_at"] = out["date"].map(cal.price_available_time)

    newest_posted = snapshots["last_price_date"].cummax().values
    first_seen = np.searchsorted(newest_posted, out["date"].values)
    covered = first_seen < len(snapshots)  # prices newer than every snapshot keep the rule
    seen_at = pd.Series([
        pd.Timestamp(f"{v.date()} 23:59", tz=cal.ET).tz_convert("UTC")
        for v in snapshots["vintage_date"].iloc[first_seen[covered]]
    ], index=out.index[covered])
    out.loc[covered, "available_at"] = np.maximum(out.loc[covered, "available_at"], seen_at)
    return out


def build_weather(raw_by_city):
    parts = []
    for city, raw in raw_by_city.items():
        part = pd.DataFrame({
            "date": pd.to_datetime(raw["DATE"]), "city": city,
            "tmax": raw["TMAX"], "tmin": raw["TMIN"],
        }).dropna()
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    out["available_at"] = out["date"].map(cal.weather_available_time)
    return out.sort_values(["date", "city"]).reset_index(drop=True)


def build_storage(current, original, events):
    """One row per week, with the weekly flow as it could be computed on release day.

    current:  Series week_ending -> level today (EIA API, includes later revisions)
    original: Series week_ending -> level as first published (EIA revisions file)
    events:   reclassifications and revisions, from reference/eia_events.csv
    """
    # First print where EIA provides it. Weeks after the file's last row have not
    # been revised, so their current value is their first print.
    level = original.combine_first(current).sort_index()
    events = events.set_index("week_ending").reindex(level.index)

    # The previous week's level as known on release day: its first print, unless a
    # revision to it was published by then.
    previous_known = events["revised_level_bcf"].fillna(level).shift(1)
    flow = level - previous_known
    # In a reclassification week the change in level is not gas flowing in or out.
    # Use the "implied flow" EIA published instead.
    flow = events["implied_flow_bcf"].fillna(flow)

    weeks = level.index
    gaps = weeks.to_series().diff().dropna().dt.days
    if not (gaps == 7).all():
        raise ValueError("storage series has missing or duplicated weeks")

    return pd.DataFrame({
        "week_ending": weeks,
        "level_bcf": level.values.astype(int),
        "flow_bcf": flow.values,
        "is_first_print": weeks >= FIRST_PRINT_START,
        "available_at": [cal.storage_release_time(w) for w in weeks],
    })


def build_decisions_and_labels(storage, prices, weather):
    events = storage[storage["week_ending"] >= FIRST_DECISION_WEEK]
    events = events[events["available_at"] <= SAMPLE_END].reset_index(drop=True)

    decisions, labels = [], []
    for row in events.itertuples():
        t = row.available_at  # we decide the moment the report is out
        known_prices = as_of(prices, t).iloc[-1]
        known_weather = as_of(weather, t).iloc[-1]
        decisions.append({
            "decision_time": t,
            "week_ending": row.week_ending,
            "flow_bcf": row.flow_bcf,
            "storage_available_at": row.available_at,
            "last_price_date": known_prices["date"],
            "last_price": known_prices["price"],
            "price_available_at": known_prices["available_at"],
            "last_weather_date": known_weather["date"],
            "weather_available_at": known_weather["available_at"],
        })

    def first_price_after(t):
        # Strictly after the release *date*: the release-day price may have been
        # set in morning trading, before the number was out.
        release_date = t.tz_convert(cal.ET).tz_localize(None).normalize()
        later = prices[prices["date"] > release_date]
        return later.iloc[0]

    # Hold from the day after one release to the day after the next.
    for this, following in zip(decisions, decisions[1:]):
        entry = first_price_after(this["decision_time"])
        exit_ = first_price_after(following["decision_time"])
        labels.append({
            "decision_time": this["decision_time"],
            "entry_date": entry["date"], "entry_price": entry["price"],
            "exit_date": exit_["date"], "exit_price": exit_["price"],
            "log_return": np.log(exit_["price"] / entry["price"]),
            "label_available_at": exit_["available_at"],
        })

    # The last release has no following release in the sample, so it has no label.
    return pd.DataFrame(decisions[:-1]), pd.DataFrame(labels)


def load_raw():
    prices = pd.read_csv(RAW / "fred_DHHNGSP.csv")
    weather = {c: pd.read_csv(RAW / f"noaa_{c}.csv") for c in STATIONS}
    api = json.loads((RAW / "eia_storage_current.json").read_text())["response"]["data"]
    current = pd.Series({pd.Timestamp(r["period"]): int(r["value"]) for r in api})
    xls = pd.read_excel(RAW / "eia_revisions.xls", header=1)
    original = pd.Series(xls["Total Lower 48"].values, index=pd.to_datetime(xls["Week ending"]))
    events = pd.read_csv(EVENTS_CSV, parse_dates=["week_ending"])
    snapshots = pd.read_csv(SNAPSHOTS_CSV, parse_dates=["vintage_date", "last_price_date"])
    return prices, snapshots, weather, current, original, events


def main():
    raw_prices, snapshots, raw_weather, current, original, events = load_raw()
    prices = build_prices(raw_prices, snapshots)
    weather = build_weather(raw_weather)
    storage = build_storage(current, original, events)
    decisions, labels = build_decisions_and_labels(storage, prices, weather)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    tables = {"storage": storage, "prices": prices, "weather": weather,
              "decisions": decisions, "labels": labels}
    for name, table in tables.items():
        table.to_csv(PROCESSED / f"{name}.csv", index=False)
        print(f"{name:10} {len(table):6} rows")


if __name__ == "__main__":
    main()
