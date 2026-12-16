"""Tests for the features. Most use tiny datasets where the answer can be done by hand."""
import numpy as np
import pandas as pd
import pytest

from src import features as ft
from src import release_calendar as cal
from src.dataset import PROCESSED


def utc(text):
    return pd.Timestamp(text, tz="UTC")


# --- storage surprise ---------------------------------------------------------------

def make_storage(flow_by_year):
    """One storage week per year, around 10 January."""
    fridays = {2015: "2015-01-09", 2016: "2016-01-08", 2017: "2017-01-06", 2018: "2018-01-05",
               2019: "2019-01-11", 2020: "2020-01-10", 2021: "2021-01-08"}
    weeks = pd.to_datetime([fridays[y] for y in flow_by_year])
    return pd.DataFrame({"week_ending": weeks, "flow_bcf": list(flow_by_year.values()),
                         "available_at": [cal.storage_release_time(w) for w in weeks]})


FLOWS = {2015: -999, 2016: -100, 2017: -110, 2018: -120, 2019: -130, 2020: -140, 2021: -90}


def test_surprise_is_flow_minus_mean_of_previous_five_years():
    value, _ = ft.storage_surprise(make_storage(FLOWS), utc("2021-01-14 16:00"))
    assert value == -90 - (-120)  # mean of 2016..2020 is -120; 2015 is too old to count


def test_surprise_does_not_include_the_current_year_in_normal():
    huge = make_storage({**FLOWS, 2021: 5000})
    value, _ = ft.storage_surprise(huge, utc("2021-01-14 16:00"))
    assert value == 5000 - (-120)


def test_surprise_ignores_a_report_until_the_second_it_is_released():
    weeks = pd.date_range("2015-01-02", "2021-01-15", freq="W-FRI")
    storage = pd.DataFrame({"week_ending": weeks, "flow_bcf": 0.0,
                            "available_at": [cal.storage_release_time(w) for w in weeks]})
    storage.loc[storage.index[-2], "flow_bcf"] = 11  # last week's report
    storage.loc[storage.index[-1], "flow_bcf"] = 22  # this week's report
    release = storage["available_at"].iloc[-1]

    before, _ = ft.storage_surprise(storage, release - pd.Timedelta(seconds=1))
    after, _ = ft.storage_surprise(storage, release)
    assert before == 11
    assert after == 22


def test_surprise_refuses_to_run_with_too_little_history():
    short = make_storage({y: f for y, f in FLOWS.items() if y >= 2018})
    with pytest.raises(ValueError, match="no storage week near"):
        ft.storage_surprise(short, utc("2021-01-14 16:00"))


# --- degree days --------------------------------------------------------------------

def test_degree_days_are_computed_per_city_before_averaging():
    weather = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-10"] * 2), "city": ["cold", "hot"],
        "tmax": [35, 95], "tmin": [15, 75],          # daily means: 25 and 85
        "available_at": [utc("2024-01-12 17:00")] * 2,
    })
    day = ft.daily_degree_days(weather).iloc[0]
    assert day["hdd"] == 20  # (40 + 0) / 2. Averaging temperatures first would give 10.
    assert day["cdd"] == 10  # (0 + 20) / 2


def make_degree_days(hdd_by_year):
    dates = pd.date_range("2009-01-01", "2024-01-31")
    frame = pd.DataFrame({"date": dates, "hdd": dates.year.map(hdd_by_year).astype(float),
                          "cdd": 0.0})
    frame["available_at"] = frame["date"].map(cal.weather_available_time)
    return frame


def test_anomaly_compares_with_exactly_the_previous_ten_years():
    hdd = {year: 20 for year in range(2009, 2025)}
    hdd[2024] = 30    # this year: 10 a day colder than normal
    hdd[2013] = 999   # eleven years ago: must not affect the norm
    hdd_anomaly, cdd_anomaly, _ = ft.degree_day_anomalies(
        make_degree_days(hdd), cal.weather_available_time("2024-01-20"))
    assert hdd_anomaly == 7 * 10
    assert cdd_anomaly == 0


def test_anomaly_refuses_a_week_with_a_missing_day():
    days = make_degree_days({year: 20 for year in range(2009, 2025)})
    days = days[days["date"] != "2019-01-17"]
    with pytest.raises(ValueError, match="incomplete weather"):
        ft.degree_day_anomalies(days, cal.weather_available_time("2024-01-20"))


# --- momentum -----------------------------------------------------------------------

def test_momentum_uses_the_newest_visible_price():
    prices = pd.DataFrame({
        "date": pd.to_datetime(["2024-02-05", "2024-03-04", "2024-03-05"]),
        "price": [2.00, 1.50, 999.0],
        "available_at": [utc("2024-02-08"), utc("2024-03-07"), utc("2024-03-21")],
    })
    value, available_at = ft.momentum(prices, utc("2024-03-07 15:30"))
    assert value == pytest.approx(np.log(1.50 / 2.00))  # 5 March exists but is not posted yet
    assert available_at == utc("2024-03-07")


# --- all features together: scramble the future, the past must not move -------------

def synthetic_tables():
    rng = np.random.default_rng(0)
    weeks = pd.date_range("2010-01-08", "2021-06-18", freq="W-FRI")
    storage = pd.DataFrame({"week_ending": weeks, "flow_bcf": rng.normal(0, 90, len(weeks)),
                            "available_at": [cal.storage_release_time(w) for w in weeks]})
    days = pd.date_range("2005-01-01", "2021-06-30")
    weather = pd.DataFrame({"date": days, "city": "chicago",
                            "tmax": rng.uniform(40, 100, len(days)),
                            "tmin": rng.uniform(0, 70, len(days)),
                            "available_at": days.map(cal.weather_available_time)})
    bdays = pd.bdate_range("2018-01-01", "2021-06-30")
    prices = pd.DataFrame({"date": bdays, "price": rng.uniform(2, 5, len(bdays)),
                           "available_at": bdays.map(cal.price_available_time)})
    times = storage.loc[storage["week_ending"].between("2019-06-01", "2021-06-01"), "available_at"]
    return times.reset_index(drop=True), storage, prices, weather


@pytest.mark.parametrize("cutoff", ["2019-11-15", "2020-06-10", "2020-12-01"])
def test_changing_the_future_does_not_change_past_features(cutoff):
    t = utc(cutoff)
    times, storage, prices, weather = synthetic_tables()
    before = ft.build_features(times, storage, prices, weather)

    s, p, w = storage.copy(), prices.copy(), weather.copy()
    s.loc[s["available_at"] > t, "flow_bcf"] = 999_999.0
    p.loc[p["available_at"] > t, "price"] = 999.0
    w.loc[w["available_at"] > t, ["tmax", "tmin"]] = -999.0
    after = ft.build_features(times, s, p, w)

    past = times <= t
    assert past.sum() > 15
    pd.testing.assert_frame_equal(before[past], after[past])
    assert not before.equals(after)  # the scrambling did reach the later rows


# --- the real output ----------------------------------------------------------------

@pytest.mark.skipif(not (PROCESSED / "features.csv").exists(),
                    reason="run `python -m src.features` first")
def test_real_every_feature_was_available_at_decision_time():
    table = pd.read_csv(PROCESSED / "features.csv")
    decision_time = pd.to_datetime(table["decision_time"], utc=True)
    columns = [c for c in table if c.endswith("_available_at")]
    assert len(columns) == 3
    for column in columns:
        assert (pd.to_datetime(table[column], utc=True) <= decision_time).all(), column
    assert not table.isna().any().any()
