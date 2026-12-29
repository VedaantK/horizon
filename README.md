# Horizon

[![CI](https://github.com/VedaantK/horizon/actions/workflows/ci.yml/badge.svg)](https://github.com/VedaantK/horizon/actions/workflows/ci.yml)

**A backtest result counts only when independent engines agree.**

## In plain English

- **What it is:** a tool that checks whether a stock-trading idea would have worked in the past. That check is called a *backtest*.
- **Why it matters:** backtests are easy to get wrong. A small bug can let a strategy "see the future", skip companies that went bankrupt, or ignore trading costs, and a bad idea ends up looking brilliant.
- **How it works:** Horizon runs the same strategy through three separately built simulators. If they disagree on any trade or on the cash left over, the result is thrown out.
- **Result:** it's the testing engine behind my [research desk](https://vedaantk.github.io/research-desk/), where I publish the ideas that failed as well as the ones that passed.

## Demo

`uv run horizon demo` runs [an example strategy](examples/swing_pullback.py) on a randomly
generated market of 40 stocks, so it needs no data files. The engines' verdict:

```text
[OK ] vectorbt vs reference: fills=87 max|Δequity|=2.328e-10 max|Δcash|=2.328e-10
[OK ] nautilus vs reference: fills=87 max|Δequity|=5.704e-09 max|Δcash|=5.704e-09
```

All three engines made the same 87 trades, and their account values never differ by more than
$0.000000006 on a $1,000,000 account.

![Demo on synthetic data: account value, and the gap between engines staying far below the rejection limit](docs/demo.png)

The strategy ends at $995,891, a small loss after $21,204 of trading costs. That is expected:
prices here are random, so there is no edge to find. The demo prints three warnings, also
expected. One says the strategy fails the statistical-significance check (Deflated Sharpe);
the other two are optional reports that need licensed data. The chart is drawn by
[`docs/demo_chart.py`](docs/demo_chart.py).

## The engines

Horizon runs every strategy through three engines and accepts the result only if
their fills, positions, cash and equity reconcile:

| Engine | Role | Independent parts |
|---|---|---|
| **reference** | Plain-Python oracle, written to be audited | Everything |
| **vectorbt** 1.1.2 | Fast research and parameter sweeps | Fill engine, cash, positions, valuation |
| **Nautilus Trader** 1.231 | Event-driven matching engine, the same code that trades live | Matching, cash account, fee model, portfolio valuation |

Futures strategies reconcile between two of them, reference and Nautilus, because vectorbt
has no margin model. A fourth simulator, **hftbacktest** 2.4.4, is not part of this check: it
is a separate tool for market-making questions (queue position, latency) and has its own
environment in `hft/`.

Shared between the engines: the data panel and one documented sizing rule
([`docs/SEMANTICS.md`](docs/SEMANTICS.md)). Both have their own golden tests.

## What's enforced
- **No look-ahead:** strategies see a read-only view truncated at the decision close and fill
  at the next open. A truncation-invariance check catches strategies that peek another way.
- **No survivorship bias:** CRSP universes come from S&P 500 membership spells keyed by
  PERMNO. Delisting returns are kept. Positions in delisted stocks are force-liquidated at
  their final value, never dropped.
- **Correct corporate actions:** P&L chains CRSP total returns. Raw prices are used only for
  same-day logic such as a $5 floor.
- **No silent repairs:** a missing return mid-history, a conflicting duplicate, low coverage or
  a lockbox breach raises an error.
- **Realistic orders:** stop-loss, take-profit (absolute or % from entry) and limit-entry
  orders fill on a documented intraday path (open -> low -> high -> close). Nautilus places
  them as real orders and decides independently whether and where they fill.
- **Liquidity:** a rebalance trades at most a set share of trailing average volume per
  session (the rest carries to later opens), and every trade pays square-root market impact.
- **Multiple-testing honesty:** every run goes into a trial ledger. The Deflated Sharpe uses
  the measured effective number of independent trials. Also available: overfitting
  probability (PBO / CSCV), purged combinatorial cross-validation, and a seeded random-selection placebo.

## Quick start
You need [uv](https://docs.astral.sh/uv/getting-started/installation/); it installs Python 3.13
if you don't have it.
```bash
git clone https://github.com/VedaantK/horizon.git && cd horizon
uv sync                 # main environment
uv run horizon demo --report reports/demo.html   # synthetic data; writes a full HTML report

(cd hft && uv sync)     # isolated hftbacktest environment, needed by some tests
./check.sh              # lint + all tests (golden, randomized reconciliation, hft)
```
The Python package is called `concordance`, the project's original name, so imports use
`concordance` while the command is `horizon`.

Real backtests use CRSP and Compustat data from WRDS, which is licensed and not included in
this repo. With your own WRDS export (see [`docs/WRDS_EXPORT.md`](docs/WRDS_EXPORT.md)):
```bash
uv run horizon ingest ~/wrds_exports
uv run horizon run examples/momentum_12_1.py --start 2000-01-01 --end 2021-12-31 \
    --placebo 200 --report reports/mom.html
uv run horizon backtest request.json -o runs/x     # JSON in, JSON + parquet out
uv run horizon reproduce runs/x                    # re-run and compare
```
Every run writes a directory with `result.json` (status, metrics, diagnostics, a
reproducibility manifest), equity/fills/positions/orders as parquet, and copies of the
strategy and request. See [`docs/RUN_API.md`](docs/RUN_API.md).
Set `CONCORDANCE_LOCKBOX=2022-01-01` to seal recent data until a logged one-shot evaluation.

## Writing a strategy
```python
from concordance.strategy import Orders, Strategy

class MyStrategy(Strategy):
    name = "my_strategy"
    def __init__(self, lookback=20):
        self.params = {"lookback": lookback}
        self.lookback = lookback
    def warmup(self): return self.lookback + 1
    def decide(self, view):            # called at each session close
        tr = view["tr_close"]          # total-return prices up to today only
        ...
        return Orders(weights=w, stop_loss_pct=..., take_profit_pct=..., entry_limit=...)
        # or plain weights, or None = hold. Negative = short; net <= 1, gross <= 2

def make_strategy(**params):
    return MyStrategy(**params)
```
The full contract (data fields, order rules, common mistakes) is
[`docs/STRATEGY_CONTRACT.md`](docs/STRATEGY_CONTRACT.md). `horizon validate file.py`
checks a file against it. [`examples/swing_pullback.py`](examples/swing_pullback.py) uses
every order type.

## Writing strategies with AI tools
`horizon formalize` turns an idea into a schema-checked spec; `horizon author`
has Claude Code or Codex implement it in an isolated workspace, with the validator in the
loop. See [`prompts/README.md`](prompts/README.md).

## Intraday research execution

`horizon intraday --bars minute_bars.parquet --signals signals.parquet -o runs/minute`
executes completed-bar stock signals at the next minute open. It is a separate
minute-bar interface; the daily `backtest` request and three-engine contract above are
unchanged. Minute execution reconciles a reference event loop with an independent
replay loop. It requires prior-minute NBBO quotes and volume, supports long and short
stops/targets, resolves same-minute stop/target ambiguity against the trade, and exits
positions at each asset's last regular-session bar. The data contract and research
workflow live in a separate (private) intraday research repository.

## Background
A few parts were ported from an earlier private project of mine, each with fixes and new
tests. [`docs/QUANTMEGA_AUDIT.md`](docs/QUANTMEGA_AUDIT.md) lists what was kept, what was
thrown away and why.
