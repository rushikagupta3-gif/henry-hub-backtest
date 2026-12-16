"""Record what FRED actually showed before each storage release, using ALFRED
(the St. Louis Fed's archive of past versions of its data).

The result is committed as reference/fred_snapshots.csv, so you do NOT need to run this.
To regenerate it (one request per release, about 30 minutes):  python -m src.fred_snapshots
"""
import time
import urllib.request
from pathlib import Path

import pandas as pd

from src import release_calendar as cal

OUT = Path(__file__).resolve().parents[1] / "reference" / "fred_snapshots.csv"


def last_price_date_in(vintage_date):
    """The newest date that had a price in DHHNGSP as FRED stood on `vintage_date`."""
    url = ("https://alfred.stlouisfed.org/graph/alfredgraph.csv"
           f"?id=DHHNGSP&vintage_date={vintage_date}")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=40) as response:
                lines = response.read().decode().strip().splitlines()[1:]
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2)
    rows = [line.split(",") for line in lines]
    return [date for date, price in rows if price not in ("", ".")][-1]


def main():
    weeks = pd.date_range("2015-06-26", "2026-11-20", freq="W-FRI")
    out = []
    for week in weeks:
        release_date = cal.storage_release_time(week).tz_convert(cal.ET).date()
        vintage = release_date - pd.Timedelta(days=1)  # the day BEFORE the release
        out.append({"vintage_date": vintage, "last_price_date": last_price_date_in(vintage)})
        print(vintage, out[-1]["last_price_date"], flush=True)
    pd.DataFrame(out).to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
