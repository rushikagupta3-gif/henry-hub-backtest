"""Tests that nothing from the future can reach a decision.

Most tests use small synthetic data and need no downloads.
The last few check known facts in the real data and are skipped if it isn't there.
"""
import numpy as np
import pandas as pd
import pytest

from src import dataset as ds
from src import release_calendar as cal
from src.download import RAW


def et(text):
    return pd.Timestamp(text, tz="America/New_York")


# --- when each source becomes public ------------------------------------------------

@pytest.mark.parametrize("week_ending, released", [
    ("2026-12-04", "2026-12-10 10:30"),  # ordinary Thursday, winter (EST)
    ("2026-07-10", "2026-07-16 10:30"),  # ordinary Thursday, summer (EDT)
    ("2024-11-22", "2024-11-27 12:00"),  # Thanksgiving: a day EARLY
    ("2025-11-07", "2025-11-14 10:30"),  # Veterans Day week: a day late
    ("2025-12-19", "2025-12-29 12:00"),  # Christmas 2025: Monday, four days late
    ("2025-12-26", "2025-12-31 12:00"),  # ...and the next report came two days later
])
def test_storage_release_time(week_ending, released):
    assert cal.storage_release_time(week_ending) == et(released)


def test_storage_week_must_end_on_friday():
    with pytest.raises(ValueError):
        cal.storage_release_time("2026-12-03")


def test_every_exception_replaces_a_thursday_exactly_once():
    ex = pd.read_csv(cal.EXCEPTIONS_CSV, parse_dates=["standard_thursday"])
    assert (ex["standard_thursday"].dt.day_name() == "Thursday").all()
    assert not ex["standard_thursday"].duplicated().any()


def test_releases_are_in_the_same_order_as_the_weeks():
    weeks = pd.date_range("2010-01-01", "2026-12-04", freq="W-FRI")
    times = pd.Series([cal.storage_release_time(w) for w in weeks])
    assert times.is_monotonic_increasing and times.is_unique


@pytest.mark.parametrize("price_date, usable", [
    ("2024-03-11", "2024-03-13 23:59"),  # Monday    -> Wednesday of the same week
    ("2024-03-12", "2024-03-20 23:59"),  # Tuesday   -> Wednesday of the next week
    ("2024-03-13", "2024-03-20 23:59"),  # Wednesday -> Wednesday of the next week
    ("2024-03-15", "2024-03-20 23:59"),  # Friday    -> Wednesday of the next week
])
def test_price_available_time(price_date, usable):
    assert cal.price_available_time(price_date) == et(usable)


def test_a_late_fred_update_delays_availability():
    raw = pd.DataFrame({"observation_date": ["2024-03-04", "2024-03-11"], "DHHNGSP": [1.5, 1.6]})
    snapshots = pd.DataFrame({  # on Wed 13 Mar FRED had still not posted Mon 11 Mar
        "vintage_date": pd.to_datetime(["2024-03-06", "2024-03-13", "2024-03-20"]),
        "last_price_date": pd.to_datetime(["2024-03-05", "2024-03-05", "2024-03-19"]),
    })
    prices = ds.build_prices(raw, snapshots)
    assert prices["available_at"].tolist() == [et("2024-03-06 23:59"), et("2024-03-20 23:59")]


def test_weather_is_not_usable_on_the_day_or_the_next_day():
    assert cal.weather_available_time("2024-01-10") == et("2024-01-12 12:00")


def test_as_of_includes_the_boundary_and_nothing_after():
    t = et("2024-01-11 10:30")
    one_second = pd.Timedelta(seconds=1)
    table = pd.DataFrame({"available_at": [t - one_second, t, t + one_second], "x": [1, 2, 3]})
    assert ds.as_of(table, t)["x"].tolist() == [1, 2]


# --- storage flow uses what was known on release day -------------------------------

def make_storage(events_rows):
    weeks = pd.date_range("2024-01-05", periods=4, freq="W-FRI")
    original = pd.Series([3000, 2900, 2800, 2700], index=weeks)
    current = pd.Series([3000, 2950, 2800, 2700], index=weeks)  # week 2 revised by +50
    events = pd.DataFrame(events_rows,
                          columns=["week_ending", "implied_flow_bcf", "revised_level_bcf"])
    events["week_ending"] = pd.to_datetime(events["week_ending"])
    events = events.astype({"implied_flow_bcf": float, "revised_level_bcf": float})
    return ds.build_storage(current, original, events)


def test_first_print_is_used_instead_of_the_revised_value():
    assert make_storage([])["level_bcf"].tolist() == [3000, 2900, 2800, 2700]


def test_published_revision_changes_the_next_weeks_flow_only():
    flow = make_storage([["2024-01-12", None, 2950]])["flow_bcf"]
    assert flow.iloc[1] == -100  # week 2's own release could not know about it
    assert flow.iloc[2] == -150  # week 3's release compares against the revised 2950
    assert flow.iloc[3] == -100


def test_reclassification_week_uses_implied_flow():
    flow = make_storage([["2024-01-19", -40, None]])["flow_bcf"]
    assert flow.iloc[2] == -40


# --- the main proof: scramble the future, the past must not move --------------------

def synthetic_inputs():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2019-06-03", "2021-06-30")
    prices = pd.DataFrame({"observation_date": days, "DHHNGSP": rng.uniform(2, 5, len(days))})
    all_days = pd.date_range("2019-06-01", "2021-06-30")
    weather = {"chicago": pd.DataFrame({"DATE": all_days,
                                        "TMAX": rng.integers(40, 90, len(all_days)),
                                        "TMIN": rng.integers(0, 40, len(all_days))})}
    weeks = pd.date_range("2019-06-07", "2021-06-18", freq="W-FRI")
    levels = pd.Series(rng.integers(1500, 3500, len(weeks)), index=weeks)
    events = pd.DataFrame({"week_ending": weeks[[20, 90]],
                           "implied_flow_bcf": [55.0, 66.0],
                           "revised_level_bcf": [2500.0, 2600.0]})
    return prices, weather, levels, levels.copy(), events


def on_time_snapshots():
    """A FRED that always posted on schedule."""
    wednesdays = pd.date_range("2019-06-05", "2021-06-30", freq="W-WED")
    return pd.DataFrame({"vintage_date": wednesdays,
                         "last_price_date": wednesdays - pd.Timedelta(days=1)})


def build(prices, weather, current, original, events):
    storage = ds.build_storage(current, original, events)
    return ds.build_decisions_and_labels(storage, ds.build_prices(prices, on_time_snapshots()),
                                         ds.build_weather(weather))


@pytest.mark.parametrize("cutoff", ["2020-02-20 10:30", "2020-07-15 09:00", "2020-11-25 12:00"])
def test_changing_the_future_does_not_change_the_past(cutoff):
    t = et(cutoff)
    prices, weather, current, original, events = synthetic_inputs()
    before, _ = build(prices, weather, current, original, events)

    # Overwrite every value that was not yet public at time t.
    p = prices.copy()
    future = p["observation_date"].map(cal.price_available_time) > t
    p.loc[future, "DHHNGSP"] = 999.0
    w = {"chicago": weather["chicago"].copy()}
    future = w["chicago"]["DATE"].map(cal.weather_available_time) > t
    w["chicago"].loc[future, ["TMAX", "TMIN"]] = -999
    future = np.array([cal.storage_release_time(x) > t for x in original.index])
    o, c, e = original.copy(), current.copy(), events.copy()
    o[future] = 999_999
    c[future] = 999_999
    e_future = e["week_ending"].map(cal.storage_release_time) > t
    e.loc[e_future, ["implied_flow_bcf", "revised_level_bcf"]] = 999_999.0

    after, _ = build(p, w, c, o, e)

    past_before = before[before["decision_time"] <= t]
    past_after = after[after["decision_time"] <= t]
    assert len(past_before) > 20
    pd.testing.assert_frame_equal(past_before, past_after)
    # Sanity check that the scrambling did something, or the test proves nothing.
    assert not before.equals(after)


# --- decisions and labels -----------------------------------------------------------

def test_every_input_was_available_at_decision_time():
    decisions, _ = build(*synthetic_inputs())
    for column in ["storage_available_at", "price_available_at", "weather_available_at"]:
        assert (decisions[column] <= decisions["decision_time"]).all(), column


def test_entry_is_strictly_after_the_release_date():
    _, labels = build(*synthetic_inputs())
    release_dates = labels["decision_time"].dt.tz_convert(cal.ET).dt.tz_localize(None).dt.normalize()
    assert (labels["entry_date"] > release_dates).all()


def test_holding_periods_are_back_to_back():
    _, labels = build(*synthetic_inputs())
    assert (labels["exit_date"].values[:-1] == labels["entry_date"].values[1:]).all()


def test_label_is_not_known_until_after_the_exit():
    _, labels = build(*synthetic_inputs())
    exit_day = labels["exit_date"].dt.tz_localize(cal.ET).dt.tz_convert("UTC")
    assert (labels["label_available_at"] > exit_day).all()


# --- known facts in the real data ---------------------------------------------------

needs_data = pytest.mark.skipif(not (RAW / "eia_revisions.xls").exists(),
                                reason="run `python -m src.download` first")


@pytest.fixture(scope="module")
def real_storage():
    _, _, _, current, original, events = ds.load_raw()
    return ds.build_storage(current, original, events).set_index("week_ending")


@needs_data
def test_real_first_print(real_storage):
    # EIA printed 2,893 and later revised it to 2,900. Traders saw 2,893.
    assert real_storage.loc["2024-05-31", "level_bcf"] == 2893


@needs_data
def test_real_large_reclassification(real_storage):
    # 51 Bcf was moved to base gas this week. Differencing levels would say about +16.
    assert real_storage.loc["2021-06-11", "flow_bcf"] == 67


@needs_data
def test_real_flow_after_a_revision(real_storage):
    previous = real_storage.loc["2026-04-10", "level_bcf"]
    this = real_storage.loc["2026-04-17", "level_bcf"]
    assert previous == 1970
    assert real_storage.loc["2026-04-17", "flow_bcf"] == this - 1960


@needs_data
def test_real_latest_flow_matches_eias_headline(real_storage):
    # The report of 10 Dec 2026 stated a net change of -23 Bcf.
    assert real_storage.loc["2026-12-04", "flow_bcf"] == -23


@needs_data
def test_real_no_decision_uses_a_price_fred_had_not_posted():
    raw_prices, snapshots, raw_weather, current, original, events = ds.load_raw()
    decisions, _ = ds.build_decisions_and_labels(
        ds.build_storage(current, original, events),
        ds.build_prices(raw_prices, snapshots), ds.build_weather(raw_weather))
    release_date = decisions["decision_time"].dt.tz_convert(cal.ET).dt.tz_localize(None).dt.normalize()
    checked = decisions.assign(vintage_date=release_date - pd.Timedelta(days=1)).merge(
        snapshots, on="vintage_date", suffixes=("", "_on_fred"))
    assert len(checked) == len(decisions)  # every single release is checked
    assert (checked["last_price_date"] <= checked["last_price_date_on_fred"]).all()
