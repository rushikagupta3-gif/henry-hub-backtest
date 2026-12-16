"""Download the raw data once and cache it in data/raw/, exactly as received.

Run:  python -m src.download
A file that already exists is never downloaded again. Delete it to refresh.
"""
import os
import urllib.parse
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

# Fixed end date for weather, so two people running this get the same sample.
WEATHER_START, WEATHER_END = "2000-01-01", "2026-11-30"
STATIONS = {
    "new_york": "USW00014732",     # LaGuardia
    "chicago": "USW00094846",      # O'Hare
    "atlanta": "USW00013874",      # Hartsfield-Jackson
    "houston": "USW00012960",      # Bush Intercontinental
    "los_angeles": "USW00023174",  # LAX
}


def fetch(url, path, what):
    if path.exists():
        print(f"cached      {path.name}")
        return
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            body = response.read()
    except Exception as error:
        # Deliberately not printing the URL: for EIA it contains the API key.
        raise SystemExit(f"Could not download {what}: {type(error).__name__}: {error}") from None
    # Write to a temp file, then rename, so a crash cannot leave a half-written cache.
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(body)
    tmp.rename(path)
    print(f"downloaded  {path.name}")


def eia_storage_url():
    key = os.environ.get("EIA_API_KEY")
    if not key:
        raise SystemExit(
            "EIA_API_KEY is not set. Get a free key at "
            "https://www.eia.gov/opendata/register.php, then run:\n"
            "  export EIA_API_KEY=your_key_here"
        )
    query = {
        "api_key": key,
        "frequency": "weekly",
        "data[0]": "value",
        "facets[series][]": "NW2_EPG0_SWO_R48_BCF",  # Lower 48 working gas, Bcf
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
        "length": 5000,
    }
    return "https://api.eia.gov/v2/natural-gas/stor/wkly/data/?" + urllib.parse.urlencode(query)


def main():
    RAW.mkdir(parents=True, exist_ok=True)

    fetch("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DHHNGSP",
          RAW / "fred_DHHNGSP.csv", "FRED Henry Hub prices")

    storage_path = RAW / "eia_storage_current.json"
    # Only ask for the key if we actually need to call the API.
    url = "" if storage_path.exists() else eia_storage_url()
    fetch(url, storage_path, "EIA storage (current values)")

    # Values as first published, for every week that was later revised. No key needed.
    fetch("https://ir.eia.gov/ngs/revisions.xls",
          RAW / "eia_revisions.xls", "EIA first-print storage values")

    for city, station in STATIONS.items():
        query = {
            "dataset": "daily-summaries", "stations": station, "dataTypes": "TMAX,TMIN",
            "startDate": WEATHER_START, "endDate": WEATHER_END,
            "units": "standard", "format": "csv",
        }
        fetch("https://www.ncei.noaa.gov/access/services/data/v1?" + urllib.parse.urlencode(query),
              RAW / f"noaa_{city}.csv", f"NOAA temperatures for {city}")


if __name__ == "__main__":
    main()
