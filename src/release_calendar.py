"""When did each observation become public?

Every function returns a timezone-aware UTC timestamp. Rules are written in New York
time (that is how EIA states them) and converted at the end, so daylight saving is handled.
When a rule is uncertain it errs LATE: being late loses a bit of signal,
being early is look-ahead bias.
"""
from pathlib import Path

import pandas as pd

ET = "America/New_York"
EXCEPTIONS_CSV = Path(__file__).resolve().parents[1] / "reference" / "release_exceptions.csv"


def _at(date, hhmm):
    return pd.Timestamp(f"{pd.Timestamp(date).date()} {hhmm}", tz=ET).tz_convert("UTC")


def storage_release_time(week_ending):
    """Storage for the week ending Friday is released the following Thursday at 10:30 ET,
    unless EIA's published holiday schedule says otherwise."""
    week_ending = pd.Timestamp(week_ending)
    if week_ending.day_name() != "Friday":
        raise ValueError(f"storage weeks end on a Friday, got {week_ending.date()}")
    thursday = week_ending + pd.Timedelta(days=6)
    exceptions = pd.read_csv(EXCEPTIONS_CSV, parse_dates=["standard_thursday"])
    match = exceptions[exceptions["standard_thursday"] == thursday]
    if len(match):
        return _at(match["release_date"].iloc[0], match["release_time_et"].iloc[0])
    return _at(thursday, "10:30")


def price_available_time(price_date):
    """The *earliest* a FRED spot price can be usable. FRED posts prices in a weekly
    batch, usually on Wednesday. A price is usable no sooner than the end of the first
    Wednesday at least two days after it (Monday -> same week; Tuesday -> next week).

    The batch is sometimes late, so this alone is not safe: dataset.build_prices also
    checks each price against what FRED actually showed at the time."""
    earliest = pd.Timestamp(price_date) + pd.Timedelta(days=2)
    days_to_wednesday = (2 - earliest.weekday()) % 7  # Monday=0, Wednesday=2
    return _at(earliest + pd.Timedelta(days=days_to_wednesday), "23:59")


def weather_available_time(obs_date):
    """A day's high and low are only final after the day ends and are reported the next
    day. We allow one extra day: usable from noon ET two days later."""
    return _at(pd.Timestamp(obs_date) + pd.Timedelta(days=2), "12:00")
