# Stage 0: Plan

**Question:** do weekly US natural gas storage surprises and weather anomalies predict short-term Henry Hub spot price changes, out of sample and after costs?

## Repo structure (proposed)

```
henry-hub-backtest/
├── README.md              # Stage 5
├── PLAN.md                # this file
├── requirements.txt       # simpler than pyproject; nothing here needs packaging
├── .gitignore             # data/, .env, caches
├── data/
│   ├── raw/               # downloads exactly as received, never edited
│   └── processed/         # point-in-time table, rebuildable from raw/
├── src/
│   ├── download.py        # 1: fetch + cache the three sources
│   ├── release_calendar.py # 1: when each observation became public
│   ├── dataset.py         # 1: join sources "as of" each decision time
│   ├── features.py        # 2: storage surprise, HDD/CDD anomaly, momentum
│   ├── models.py          # 3: ridge, then gradient boosting
│   ├── backtest.py        # 3: walk-forward loop, positions, costs, metrics
│   └── overfitting.py     # 4: trial log, deflated Sharpe, permutation test
├── tests/
│   ├── test_timing.py
│   ├── test_features.py
│   └── test_backtest.py
├── notebooks/             # plots and exploration only; no logic lives here
└── results/               # trial log, metrics, figures (committed)
```

## Source checks (run 16 Dec 2026)

| Source | Reachable? | History | Key? | When it is available |
|---|---|---|---|---|
| FRED `DHHNGSP` (CSV endpoint) | Yes | 1997 to 8 Dec 2026; very sparse before 2007, near complete from 2008 | No | Weekly batch, usually on Wednesday. Checked against ALFRED vintages: on Tue 12 Mar 2024 the newest price was 5 Mar; on Wed 13 Mar it was 12 Mar |
| EIA API v2, series `NW2_EPG0_SWO_R48_BCF` | Yes (403 without a key; data returned with EIA's public `DEMO_KEY`, one request timed out) | 884 weeks, 1 Jan 2010 to 4 Dec 2026 | Free | Thursday 10:30 ET for the week ending the previous Friday, with holiday exceptions (Wed 12:00, Fri 10:30, once a Monday) |
| NOAA NCEI daily summaries (TMAX, TMIN) | Yes | LGA, ORD, ATL, IAH, LAX: **zero missing days**, 1 Jan 2000 to 30 Nov 2026 | No | Observations are public about a day later in real time; the NCEI archive itself currently lags about 10 days |
| Open-Meteo archive (fallback) | Yes | Covers 2000 onward | No | ERA5 lags about 7 days. **The default endpoint silently fills recent days with non-ERA5 data**, so it would need `models=era5` |

## Choices

1. **Weather from NOAA airport stations**, Open-Meteo as fallback. These are measurements people could see at the time. ERA5 is a reanalysis computed after the fact. Assume a 2-day availability lag.
2. **One row per storage release** (~880 rows). The release is the event being tested.
3. **Trade timing:** features frozen at the release; enter at the *next* trading day's spot price, exit at the corresponding price after the following release. The release-day price is never an entry price, because cash gas trades largely in the morning, around or before 10:30 ET.
4. **Price features obey FRED's lag.** On a Thursday, momentum may use prices through Tuesday at the latest. The forward return (the label) may use later prices, since it is the outcome.
5. **Sample:** storage from 2010 sets the start. Weather from 2000 gives a full trailing 10-year norm from the first row. Seasonal storage expectation needs about 5 past years, so usable features start about 2015.

## Risks to handle or disclose

- **Revised storage data.** The API returns today's values, not the first print (EIA revises when changes are >= 4 Bcf). Stage 1 will look for first-print values; if unavailable, this is a stated look-ahead limitation.
- **Reclassifications.** A week-on-week difference in levels can include gas reclassified between base and working gas, which would look like a fake surprise. EIA publishes "implied flow" for this; Stage 1 must handle it.
- **Holiday release dates.** A naive "period end + 6 days" rule is wrong for some weeks. Needs an explicit calendar and tests.
- **"Surprise" is relative to a seasonal norm**, not to the analyst consensus the market actually prices.
- **Spot is not tradable** by a financial account and is hard to short. The backtest measures predictability with a paper P&L; it is not evidence of a deployable strategy.
- **Fat tails.** Spot ranged from $1.21 to $30.72. A few winter spikes could produce most of any Sharpe, so results need to be shown with and without them.
- **Small sample.** Roughly 600 usable weekly rows, fewer out of sample. A null result is quite likely and is a valid outcome.

## EIA API key

1. Register at https://www.eia.gov/opendata/register.php (name + email; key arrives by email).
2. `export EIA_API_KEY=...` in the shell. Code reads `os.environ["EIA_API_KEY"]` and fails with a clear message if unset. The key is never written to the repo.
