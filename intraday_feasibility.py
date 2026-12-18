"""Can 5 'moving' Nifty 50 stocks a day, 5-10 point targets, Rs 50,000 at 5x intraday leverage
make money after costs? Simulated on the last ~60 days of 5-minute bars.

Plan simulated (rules fixed before running):
  Capital Rs 50,000, intraday (MIS) leverage 5x -> Rs 2,50,000 buying power, Rs 50,000 per stock, 5 stocks.
  Pick 5 movers at 9:30, two ways:
     'gap+15m'  : biggest absolute move from yesterday's close to the 9:30 price
     'yday range': highest previous-day range as % of price (known before the open)
  Entry: opening-range breakout. After 9:30, buy if price breaks the 9:15-9:30 high, short if it
         breaks the low (first break wins), until 14:30. One trade per stock per day.
  Exits tested: target/stop of 5/5 points, 10/10, 10/5 (2:1), and 0.5%/0.5% of price.
         Anything still open is squared off at the 15:15 bar close.
  Fill model: entry at the breakout level + 0.03% slippage; exits at the level -0.03%;
         if one 5-minute bar touches both target and stop, the stop is assumed (no intrabar data).
  Costs (per order): brokerage min(Rs 20, 0.03%), STT 0.025% on sell, NSE 0.00297%, SEBI 0.0001%,
         stamp 0.003% on buy, GST 18% on brokerage+NSE+SEBI.
  Baseline: same entries with a coin-flip direction, to see whether the breakout direction adds anything.
"""
from __future__ import annotations

import datetime as dt
import pathlib
import pickle

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
CAPITAL, LEVERAGE, N_STOCKS = 50_000, 5, 5
PER_STOCK = CAPITAL * LEVERAGE / N_STOCKS
SLIP = 0.0003
EXITS = {"5/5 pts": ("pts", 5, 5), "10/10 pts": ("pts", 10, 10), "10/5 pts": ("pts", 10, 5), "0.5%/0.5%": ("pct", .005, .005)}


def costs(buy_val: float, sell_val: float) -> float:
    brk = min(20, 0.0003 * buy_val) + min(20, 0.0003 * sell_val)
    exch = 0.0000297 * (buy_val + sell_val)
    sebi = 0.000001 * (buy_val + sell_val)
    return brk + exch + sebi + 0.00025 * sell_val + 0.00003 * buy_val + 0.18 * (brk + exch + sebi)


def day_frames(data: dict):
    days = sorted({t.date() for t in next(iter(data.values())).index})
    today = dt.date.today()
    days = [d for d in days if d != today]  # skip a partial day
    by = {s: {d: g for d, g in df.groupby(df.index.date)} for s, df in data.items()}
    return days, by


def simulate_trade(bars: pd.DataFrame, orh: float, orl: float, mode, tgt, stp, direction_override=None):
    """Returns (side, entry, exit, exit_reason) or None. bars = 9:30 onward."""
    trade = None
    for t, b in bars.iterrows():
        if t.time() > dt.time(14, 30):
            break
        up, dn = b.High > orh, b.Low < orl
        if up or dn:
            side = 1 if (up and not dn) or (up and dn and b.Open >= (orh + orl) / 2) else -1
            if direction_override is not None:
                side = direction_override
            lvl = orh if side == 1 else orl
            if direction_override is not None:
                lvl = orh if up else orl  # same entry moment and price, random direction
            entry = lvl * (1 + SLIP * side)
            trade = (t, side, entry)
            break
    if trade is None:
        return None
    t0, side, entry = trade
    T = tgt if mode == "pts" else entry * tgt
    S = stp if mode == "pts" else entry * stp
    tp, sl = entry + side * T, entry - side * S
    after = bars[bars.index > t0]
    for t, b in after.iterrows():
        hit_sl = b.Low <= sl if side == 1 else b.High >= sl
        hit_tp = b.High >= tp if side == 1 else b.Low <= tp
        if hit_sl:
            return side, entry, sl * (1 - SLIP * side), "stop"
        if hit_tp:
            return side, entry, tp * (1 - SLIP * side), "target"
        if t.time() >= dt.time(15, 15):
            return side, entry, b.Close * (1 - SLIP * side), "3:15 exit"
    last = after.iloc[-1] if len(after) else bars.iloc[-1]
    return side, entry, last.Close * (1 - SLIP * side), "3:15 exit"


def run(data, days, by, select: str, exit_name: str, coin: bool = False, seed: int = 7):
    mode, tgt, stp = EXITS[exit_name]
    rng = np.random.default_rng(seed)
    trades = []
    for k, d in enumerate(days[1:], start=1):
        pd_ = days[k - 1]
        cands = []
        for s in data:
            g, gp = by[s].get(d), by[s].get(pd_)
            if g is None or gp is None or len(g) < 60:
                continue
            first = g[g.index.time < dt.time(9, 30)]
            if len(first) < 3:
                continue
            pc = gp.Close.iloc[-1]
            if select == "gap+15m":
                score = abs(first.Close.iloc[-1] / pc - 1)
            else:
                score = (gp.High.max() - gp.Low.min()) / pc
            cands.append((score, s, first.High.max(), first.Low.min(), g[g.index.time >= dt.time(9, 30)]))
        for score, s, orh, orl, rest in sorted(cands, key=lambda x: -x[0])[:N_STOCKS]:
            ov = int(rng.choice([1, -1])) if coin else None
            r = simulate_trade(rest, orh, orl, mode, tgt, stp, ov)
            if r is None:
                continue
            side, entry, exitp, why = r
            qty = int(PER_STOCK // entry)
            if qty < 1:
                continue
            bv, sv = (entry * qty, exitp * qty) if side == 1 else (exitp * qty, entry * qty)
            gross = side * (exitp - entry) * qty
            c = costs(bv, sv)
            trades.append(dict(day=d, sym=s, side=side, entry=entry, exit=exitp, qty=qty, why=why,
                               points=side * (exitp - entry), gross=gross, cost=c, net=gross - c))
    return pd.DataFrame(trades)


def summary(t: pd.DataFrame) -> dict:
    if t.empty:
        return {}
    daily = t.groupby("day").net.sum()
    eq = CAPITAL + daily.cumsum()
    return dict(days=len(daily), trades=len(t), win_trades=(t.net > 0).mean() * 100,
                target_hit=(t.why == "target").mean() * 100, stop_hit=(t.why == "stop").mean() * 100,
                avg_pts=t.points.mean(), day_win=(daily > 0).mean() * 100, avg_day=daily.mean(),
                best_day=daily.max(), worst_day=daily.min(), total=daily.sum(),
                ret_pct=daily.sum() / CAPITAL * 100, cost_total=t.cost.sum(),
                max_dd=(eq - eq.cummax()).min(), days_5pts=None)


def main():
    data = pickle.load(open(HERE / "data" / "intraday_5m.pkl", "rb"))
    days, by = day_frames(data)
    print(f"Simulating {len(days) - 1} days ({days[1]} to {days[-1]}), Rs {CAPITAL:,} x{LEVERAGE} leverage, "
          f"Rs {PER_STOCK:,.0f} per stock, {N_STOCKS} stocks/day\n")
    rows = []
    for sel in ("gap+15m", "yday range"):
        for ex in EXITS:
            t = run(data, days, by, sel, ex)
            s = summary(t)
            s["coin_total"] = np.mean([summary(run(data, days, by, sel, ex, coin=True, seed=k))["total"]
                                       for k in range(5)])
            rows.append(dict(select=sel, exit=ex, **s))
            t.assign(select=sel, exit_rule=ex).to_csv(HERE / "data" / f"intraday_trades_{sel.replace(' ', '_').replace('+', '')}_{ex.replace('/', '-').replace(' ', '').replace('%', 'pct')}.csv", index=False)
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    cols = ["select", "exit", "trades", "win_trades", "target_hit", "stop_hit", "avg_pts", "day_win", "avg_day",
            "best_day", "worst_day", "total", "ret_pct", "cost_total", "max_dd", "coin_total"]
    print(res[cols].round(1).to_string(index=False))
    res.to_csv(HERE / "reports" / "intraday_feasibility.csv", index=False)

    # How big is 5-10 points for each stock? (share of price and rupees at Rs 50k exposure)
    px = pd.Series({s: df.Close.iloc[-1] for s, df in data.items()}).sort_values()
    print("\n5 / 10 points as % of price, and Rs per 10 points at Rs 50k per stock:")
    for s in list(px.index[:4]) + list(px.index[-4:]):
        q = int(PER_STOCK // px[s])
        print(f"  {s:<11} price {px[s]:>9,.1f}  5pts={5/px[s]*100:5.2f}%  10pts={10/px[s]*100:5.2f}%  qty {q:>4}  10pts = Rs {10*q:,.0f}")


if __name__ == "__main__":
    main()
