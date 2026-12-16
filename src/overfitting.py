"""Could the backtest results be luck?

Run:  python -m src.overfitting      (after python -m src.backtest)

The decision rule, fixed before this was first run:
    We call a model's timing a signal only if its permutation p-value,
    Bonferroni-corrected for every trial in results/trials.csv, is below 0.05.

The deflated Sharpe ratio is reported as a second opinion, with two cautions. It asks
"is the Sharpe above zero?", which a long-only position can pass with no model at all.
And its skew adjustment rewards positive skew, so one enormous winning week can inflate
it. We print it for buy-and-hold, and under a normal assumption, to make both visible.
"""
from statistics import NormalDist

import numpy as np
import pandas as pd

from src.backtest import COST_BPS, RESULTS, TRIALS, WEEKS_PER_YEAR, sharpe_ratio
from src.models import MODELS

N_PERMUTATIONS = 100_000
ALPHA = 0.05
SEED = 0


def sharpe_of_each_row(pnl):
    """Annualised Sharpe of every row of a 2-D array (one row per simulated strategy)."""
    return pnl.mean(axis=1) / pnl.std(axis=1, ddof=1) * np.sqrt(WEEKS_PER_YEAR)


def permutation_test(positions, returns, n=N_PERMUTATIONS, seed=SEED):
    """p-value for the null hypothesis "which weeks we were long or short is unrelated
    to what the price did".

    We shuffle the positions across weeks and recompute the Sharpe. Shuffling keeps the
    number of long and short weeks, and keeps the returns (spikes included) exactly as
    they were. It destroys only the timing, which is the thing being tested.

    Uses P&L before costs: shuffling changes how often we trade, and we don't want
    a difference in costs to be mistaken for a difference in skill."""
    positions, returns = np.asarray(positions, dtype=float), np.asarray(returns)
    actual = sharpe_ratio(positions * returns)

    rng = np.random.default_rng(seed)
    at_least_as_good = 0
    for start in range(0, n, 10_000):  # in batches, to keep memory small
        size = min(10_000, n - start)
        shuffled = rng.permuted(np.tile(positions, (size, 1)), axis=1)
        null = sharpe_of_each_row(shuffled * returns)
        at_least_as_good += (null >= actual - 1e-12).sum()  # tolerance: ties count

    # The +1s count the real ordering as one of the permutations, so p is never 0.
    return (1 + at_least_as_good) / (1 + n)


def bonferroni(p, n_trials):
    """If we had n_trials chances to get lucky, a p-value has to be n_trials times smaller."""
    return min(1.0, p * n_trials)


def deflated_sharpe_ratio(pnl, n_trials, assume_normal=False):
    """Bailey & Lopez de Prado (2014). The probability that the true Sharpe is above
    the Sharpe we would expect from the best of n_trials strategies with no skill.

    Everything here is in weekly (not annualised) units. For the spread of Sharpes
    across no-skill trials we use its theoretical value 1/(T-1), since two trials
    are far too few to estimate it."""
    pnl = np.asarray(pnl)
    T = len(pnl)
    sr = pnl.mean() / pnl.std(ddof=1)
    z = (pnl - pnl.mean()) / pnl.std(ddof=0)
    skew, kurtosis = (z**3).mean(), (z**4).mean()
    if assume_normal:
        skew, kurtosis = 0.0, 3.0

    normal = NormalDist()
    if n_trials == 1:
        hurdle = 0.0  # no selection took place
    else:
        euler_gamma = 0.5772156649
        hurdle = np.sqrt(1 / (T - 1)) * (
            (1 - euler_gamma) * normal.inv_cdf(1 - 1 / n_trials)
            + euler_gamma * normal.inv_cdf(1 - 1 / (n_trials * np.e)))

    # Variance term of the Sharpe estimator, adjusted for skew and fat tails.
    spread = np.sqrt(1 - skew * sr + (kurtosis - 1) / 4 * sr**2)
    return normal.cdf((sr - hurdle) * np.sqrt(T - 1) / spread)


def best_of_n_by_luck(returns, n_values=(1, 2, 5, 10, 20, 50), repeats=10_000, seed=SEED):
    """How good does the best of N coin-flip strategies look on these same returns?"""
    rng = np.random.default_rng(seed)
    rows = []
    for n in n_values:
        best = np.full(repeats, -np.inf)
        for _ in range(n):
            coins = rng.choice([-1.0, 1.0], size=(repeats, len(returns)))
            best = np.maximum(best, sharpe_of_each_row(coins * returns))
        rows.append({"strategies_tried": n, "median_best_sharpe": np.median(best),
                     "95th_percentile": np.quantile(best, 0.95)})
    return pd.DataFrame(rows)


def main():
    weekly = pd.read_csv(RESULTS / "weekly_pnl.csv")
    returns = weekly["price_return"].to_numpy()
    n_trials = len(pd.read_csv(TRIALS))

    rows = []
    for name in MODELS:
        positions = weekly[f"{name}_position"].to_numpy()
        net = weekly[f"{name}_pnl"].to_numpy()
        p = permutation_test(positions, returns)
        p_corrected = bonferroni(p, n_trials)
        rows.append({
            "strategy": name,
            "net_sharpe": sharpe_ratio(net),
            "permutation_p": p,
            "bonferroni_p": p_corrected,
            "deflated_sharpe": deflated_sharpe_ratio(net, n_trials),
            "deflated_sharpe_if_normal": deflated_sharpe_ratio(net, n_trials, assume_normal=True),
            "signal": p_corrected < ALPHA,
        })
    table = pd.DataFrame(rows)

    # For comparison only: the same deflated Sharpe for a "strategy" with no model at all.
    hold = weekly["buy_and_hold_pnl"].to_numpy()
    benchmark = pd.DataFrame([{
        "strategy": "buy_and_hold", "net_sharpe": sharpe_ratio(hold),
        "deflated_sharpe": deflated_sharpe_ratio(hold, n_trials),
        "deflated_sharpe_if_normal": deflated_sharpe_ratio(hold, n_trials, assume_normal=True),
    }])
    table = pd.concat([table, benchmark], ignore_index=True)
    luck = best_of_n_by_luck(returns)

    table.round(4).to_csv(RESULTS / "significance.csv", index=False)
    luck.round(3).to_csv(RESULTS / "best_of_n_by_luck.csv", index=False)
    print(f"trials in log: {n_trials}   permutations: {N_PERMUTATIONS:,}\n")
    print(table.round(3).to_string(index=False, na_rep="-"))
    print(f"\nBest Sharpe (before costs) from coin-flip strategies on the same {len(returns)} weeks")
    print(luck.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
