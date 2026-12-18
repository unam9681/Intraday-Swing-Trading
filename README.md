# Nifty 50 intraday and swing paper trading

Research and **paper trading** (simulated, no real orders) on Nifty 50 stocks, NSE cash market.
Educational testing only, not investment advice.

Live dashboards (GitHub Pages): open `docs/index.html` on the Pages site.

## What runs every weekday (Windows Task Scheduler)
| Task | Time | Script | What it does |
|---|---|---|---|
| Nifty50 Paper Trading | 09:14 | `run_paper.cmd` -> `paper_trader.py` | Picks 5 stocks at 9:30, trades opening-range breakouts on paper, Rs 50k at 5x, squares off 15:15 |
| Nifty50 Swing Paper | 16:00 | `run_swing.cmd` -> `swing_paper.py` | Rs 50k monthly momentum portfolio (top 10 by 12-1 month return), rebalanced the first trading day of each month |
| Nifty50 Setup Scan | 09:20 | `run_scan.cmd` -> `nifty_scanner.py` | Daily setup scan report |

Both paper traders call `publish.py`, which copies the dashboards to `docs/` and pushes them.

## Research scripts
- `backtest.py`, `sensitivity.py`: daily setups on Nifty 50 (none passed)
- `research.py`, `tom_robustness.py`: momentum, low volatility, 52-week high, turn of the month, 200-day filter
- `intraday_feasibility.py`: the 5-stock, 5-10 point intraday plan (lost money in all 8 versions)
- `pick920.py`, `pick920_check.py`: 9:20 picker using history + opening (failed on real 9:20 entries)
- `swing_backtest.py`: the swing rules with Rs 50k, whole shares and delivery costs

## Setup
```
python -m venv .venv
.venv\Scripts\pip install yfinance pandas numpy requests
.venv\Scripts\python get_history.py      # daily data since 2009
.venv\Scripts\python get_intraday.py     # last 60 days of 5-minute bars
```
Data comes from Yahoo Finance and NSE's public index list. Backtests use today's Nifty 50 members (survivorship bias).
