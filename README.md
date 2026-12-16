# Do storage surprises and weather predict Henry Hub gas prices?

A point-in-time, walk-forward backtest of whether weekly US natural gas storage surprises and temperature anomalies predict the next week's change in the Henry Hub spot price, out of sample and after costs.

**Short answer: not at a level I can distinguish from luck.** The better of two models had a net Sharpe ratio of 0.57, against 0.58 for buying and holding. A permutation test of its timing gives p = 0.064, or p = 0.129 after correcting for the two models tried.

![Cumulative net P&L of ridge, gradient boosting, momentum and buy-and-hold, with and without the two largest price moves](results/cumulative_pnl.png)

## The question

Every Thursday the EIA reports how much natural gas went into or came out of underground storage. More gas than normal suggests a looser market and lower prices; unusually cold or hot weather suggests more demand and higher prices. Both ideas are well known. The question is whether, using only information that was public at the time, they say anything useful about the *following* week's price.

## Data

| Data | Source | When I treat it as known |
|---|---|---|
| Henry Hub daily spot price | [FRED `DHHNGSP`](https://fred.stlouisfed.org/series/DHHNGSP) | Not before FRED had actually posted it, checked against [ALFRED](https://alfred.stlouisfed.org/series?seid=DHHNGSP) snapshots from before every release |
| Weekly working gas in storage, Lower 48 | [EIA API](https://www.eia.gov/opendata/) and EIA's [file of first-published values](https://ir.eia.gov/ngs/revisions.xls) | At EIA's scheduled release time: usually Thursday 10:30 ET, with [holiday exceptions](reference/release_exceptions.csv) |
| Daily high and low temperature at five airports (New York, Chicago, Atlanta, Houston, Los Angeles) | [NOAA NCEI](https://www.ncei.noaa.gov/) | Noon ET, two days after the observation (an assumption) |

The sample is 595 storage releases, for weeks ending June 2015 to November 2026.

## Method

### 1. Point-in-time dataset

There is one decision per storage release. Each input carries an `available_at` timestamp, and only rows with `available_at <= decision_time` can be used. Three details mattered:

- **Revisions.** EIA revises storage figures. I use the values as first published, and a revision only enters once it had been published.
- **Reclassifications.** Gas is occasionally relabelled between working and base gas, which moves the reported level without any gas flowing. In those weeks I use EIA's published implied flow. In one week in June 2021, naive differencing gives +16 Bcf instead of +67.
- **Publication lag.** FRED posts prices in a roughly weekly batch that is sometimes late. A plausible rule ("available by Wednesday") would have used prices that were not yet posted in 88 of the 595 weeks.

The tests include replacing all data after a cutoff date with garbage and asserting that the dataset, features and predictions before the cutoff do not change.

### 2. Features

- **Storage surprise:** the week's flow minus the average flow for the same week in the previous five years.
- **HDD and CDD anomalies:** heating and cooling degree days (base 65°F, computed per city and then averaged) over the latest visible seven days, minus the average for the same days in the previous ten years.
- **Momentum:** the four-week log price change. Used only as a baseline; the models do not see it.

### 3. Walk-forward backtest

- At each release, both models are refit on an expanding window and predict the log price change from the day after this release to the day after the next one.
- A past week is allowed into the training set only once its outcome was public. This leaves a gap between train and test.
- The first prediction comes after 260 weeks of usable history.
- Models: ridge regression (`alpha=10`, features standardised within each training window) and gradient boosting (100 trees, depth 2, learning rate 0.05). Both were specified before the first backtest run and not tuned afterwards.
- Position: long $1 if the prediction is positive, short $1 if negative. Costs: 20 basis points per $1 traded.

### 4. Overfitting controls

- Every distinct configuration (model, features, windows, cost assumption) run through the backtest is recorded in [`results/trials.csv`](results/trials.csv). There are two.
- The decision rule was fixed before running the tests: call it a signal only if the permutation p-value, Bonferroni-corrected for the number of logged trials, is below 0.05.
- The permutation test shuffles each model's long/short positions across weeks 100,000 times and compares Sharpe ratios before costs.

## Results

334 out-of-sample weeks, July 2020 to November 2026.

### Performance, net of 20 bps

| Strategy | Sharpe | Max drawdown | Turnover per year | Hit rate |
|---|---:|---:|---:|---:|
| Ridge | 0.57 | 176% | 40.5× | 52.3% |
| Gradient boosting | −0.10 | 1,011% | 35.8× | 52.9% |
| Momentum baseline | −0.52 | 1,407% | 23.7× | 51.2% |
| Buy and hold | 0.58 | 164% | 0.3× | 54.7% |

P&L is for a constant $1 position, without compounding. Drawdown is measured against that $1, so a figure above 100% would have wiped out an unleveraged account. Sharpe ratios are annualised from weekly P&L with no risk-free rate.

### Is it luck?

| Model | Permutation p | Bonferroni p (2 trials) | Signal? |
|---|---:|---:|:---:|
| Ridge | 0.064 | 0.129 | No |
| Gradient boosting | 0.754 | 1.000 | No |

For scale, on these same 334 weeks, the best of 10 strategies that choose long or short by coin flip has a median Sharpe of 0.57 before costs, and the best of 20 has a median of 0.63 ([full table](results/best_of_n_by_luck.csv)). Ridge's Sharpe before costs is 0.59.

### The results depend on very few weeks

From 16 to 23 January 2026 the spot price rose 904%. Ridge was long, and that one week accounts for 61% of its total net P&L.

| Sharpe, net | All weeks | Without the largest price move | Without the two largest |
|---|---:|---:|---:|
| Ridge | 0.57 | 0.47 | 0.26 |
| Gradient boosting | −0.10 | 0.50 | 0.31 |
| Momentum baseline | −0.52 | −0.36 | −0.09 |
| Buy and hold | 0.58 | 0.49 | 0.29 |

(This is a diagnostic. Choosing which weeks to drop uses hindsight.)

### A note on the deflated Sharpe ratio

I also computed the deflated Sharpe ratio (Bailey and López de Prado, 2014). Ridge scores 0.96, which would look like a pass at the 95% level, but buy-and-hold scores 0.97 with no model at all. The test asks whether the Sharpe is above zero rather than whether there is timing skill, and its skew adjustment rewards the single huge winning week: assuming normal returns, the two scores fall to 0.82 and 0.83. I therefore do not treat it as evidence of a signal.

## Limitations

**Spot prices, not futures.** I used spot prices because a naively stitched front-month futures series jumps every time it rolls to the next contract, and those jumps are not returns anyone could have earned. The cost is that spot gas is a physical, next-day product: a financial trader cannot simply hold or short it, and the spot series has extreme short-lived spikes. These results are about predictability of the spot price and are **not evidence of a tradable strategy**. A proper futures version would need:

- **Contract-level data:** prices for each individual NYMEX NG contract month, with volume and open interest, so returns are always computed within a single contract.
- **Explicit roll rules:** when to move to the next contract (for example, a fixed number of days before expiry), decided in advance, with the cost of each roll charged.
- **Point-in-time weather forecasts:** futures react to changes in the *forecast* well before the weather happens. Realised temperatures, as used here, are likely to be stale by the time they are observed. This needs archived forecast vintages as they were issued, not reanalysis or today's best estimate.

**Other limitations:**

- **The surprise is relative to a seasonal average, not to market expectations.** Prices should respond to the difference from the analyst consensus, which I do not have. A null result here does not imply that the market ignores storage reports.
- **Low power.** 334 weekly observations of a very volatile, fat-tailed series can miss a small real effect. Failing to find a signal is not proof that there is none.
- **Weather is coarse.** Five airports, equally weighted, not weighted by gas consumption. The two-day availability lag is assumed, and NOAA may have corrected some values after the fact.
- **Not everything is perfectly point-in-time.** Storage values before June 2015 are revised figures (they enter only the seasonal averages). Release times come from EIA's published schedules and would not capture an unannounced delay. FRED price availability is checked against past snapshots, but the price values themselves are today's.
- **Some inputs are hand-compiled.** [Release-time exceptions](reference/release_exceptions.csv) and [reclassifications and revisions](reference/eia_events.csv) were transcribed from EIA pages and files. Where archived schedules disagreed (July 2019), I used the later date.
- **The backtest is simple.** Constant position size, execution at the next day's spot price, a flat cost per trade, and no margin, financing or market impact.
- **The permutation test assumes weeks are exchangeable.** Gas volatility is seasonal and clustered, so the p-values are approximate.

## Running it

Developed on Python 3.13. You need a free [EIA API key](https://www.eia.gov/opendata/register.php).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export EIA_API_KEY=your_key_here

python -m src.download      # fetch and cache raw data in data/raw/
python -m src.dataset       # build the point-in-time tables
python -m src.features      # compute features
python -m src.backtest      # walk-forward backtest -> results/
python -m src.plot          # the chart above
python -m src.overfitting   # permutation test, Bonferroni, deflated Sharpe

pytest
```

The sample end date is fixed in the code. The sources can revise or extend their history, so a download made much later may not reproduce every number exactly.

## Project layout

```
src/
  download.py          fetch and cache raw data
  release_calendar.py  when each observation became public
  dataset.py           point-in-time tables, decisions and labels
  features.py          storage surprise, degree-day anomalies, momentum
  models.py            ridge and gradient boosting
  backtest.py          walk-forward loop, costs, metrics, trial log
  overfitting.py       permutation test, Bonferroni, deflated Sharpe
  plot.py              cumulative P&L chart
  fred_snapshots.py    one-off: rebuild the record of when FRED posted prices
tests/                 timing, features, backtest accounting, significance tests
reference/             release-time exceptions, EIA events, FRED snapshots
results/               metrics, weekly P&L, trial log, significance tests, chart
```
