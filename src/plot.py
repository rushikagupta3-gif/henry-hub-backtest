"""Draw the cumulative P&L chart from the saved backtest output.

Run:  python -m src.plot      (after python -m src.backtest)
"""
import matplotlib

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt
import pandas as pd

from src.backtest import RESULTS

# name in the csv: (label, colour, line style). Line style differs too, so the
# chart does not rely on colour alone.
STRATEGIES = {
    "ridge": ("Ridge", "#257de0", "-"),
    "gradient_boosting": ("Gradient boosting", "#f47230", "--"),
    "momentum": ("Momentum", "#00b894", "-."),
    "buy_and_hold": ("Buy and hold", "#666666", ":"),
}


def draw(ax, weekly, title):
    for name, (label, colour, style) in STRATEGIES.items():
        ax.plot(weekly["exit_date"], weekly[f"{name}_pnl"].cumsum(),
                label=label, color=colour, linestyle=style, linewidth=2)
    ax.axhline(0, color="#c2c2c2", linewidth=1, zorder=0)
    ax.set_title(title, loc="left", fontsize=11, color="#191919")
    ax.set_ylabel(r"Cumulative net P&L (\$, per \$1 position)", color="#666666", fontsize=9)
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.6)
    ax.tick_params(colors="#666666", labelsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")


def main():
    weekly = pd.read_csv(RESULTS / "weekly_pnl.csv", parse_dates=["exit_date"])
    two_largest = weekly["price_return"].abs().nlargest(2).index
    without = weekly.copy()
    without.loc[two_largest, [f"{name}_pnl" for name in STRATEGIES]] = 0

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True)
    draw(top, weekly, f"All {len(weekly)} out-of-sample weeks")
    draw(bottom, without, "The same, with P&L from the two largest price moves set to zero")
    top.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
    fig.text(0.01, 0.005, "Walk-forward, Henry Hub spot, net of 20 bps per \\$1 traded. "
             "The two panels have different y-axis scales.", fontsize=8, color="#666666")
    fig.tight_layout()
    fig.savefig(RESULTS / "cumulative_pnl.png", dpi=150)
    print("saved results/cumulative_pnl.png")


if __name__ == "__main__":
    main()
