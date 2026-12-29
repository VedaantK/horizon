"""Draw docs/demo.png: the `horizon demo` run in all three engines (synthetic data).

Run:  uv run python docs/demo_chart.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from concordance.api import load_strategy
from concordance.cli import DEMO_STRATEGY, demo_panel
from concordance.costs import CostModel, LiquidityModel
from concordance.reconcile import MONEY_TICK, REL_FLOAT
from concordance.runner import run

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"vectorbt": "#257de0", "nautilus": "#f47230"}

panel = demo_panel()
start = panel.meta["warmup_sessions"]
# The same settings as `horizon demo`.
out = run(panel, load_strategy(DEMO_STRATEGY, {}), CostModel(commission_bps=1.0),
          liquidity=LiquidityModel(window=10, min_obs=5))
print(out.report.summary())
ref = out.results["reference"]
print(f"final equity {ref.equity[-1]:.2f}, {len(ref.fills)} fills")

x = panel.sessions[start:]
plt.rcParams.update({"font.size": 10, "text.color": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID})
fig, (top, bot) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained")
fig.suptitle("horizon demo: synthetic market, not a real result", x=0.01, ha="left",
             fontweight="bold")

top.plot(x, ref.equity[start:] / 1e6, color=INK, lw=2)
top.set_title("Account value, $ millions (reference engine)", loc="left", fontsize=10)

fills = np.cumsum(np.bincount(ref.fills["session"], minlength=len(ref.equity)))
allowed = MONEY_TICK * (fills + 1) + REL_FLOAT * np.abs(ref.equity)
bot.plot(x, allowed[start:], color=MUTED, lw=1.5, ls="--")
bot.annotate("rejected above this line", (x[0], allowed[start]), xytext=(0, 5),
             textcoords="offset points", color=MUTED)
for name, color in COLORS.items():
    gap = np.abs(out.results[name].equity - ref.equity)[start:]
    # Log scale: an exact match is drawn at the bottom of the axis.
    bot.plot(x, np.maximum(gap, 1e-11), color=color, lw=2, label=f"{name} vs reference")
bot.set_yscale("log")
bot.set_ylim(1e-11, 1e-1)
bot.set_title("Gap between engines in account value, $ (log scale; exact matches sit at the "
              "bottom)", loc="left", fontsize=10)
bot.legend(frameon=False, loc="upper right", ncols=2)

for ax in (top, bot):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
fig.savefig(Path(__file__).with_name("demo.png"), dpi=150)
