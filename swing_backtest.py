"""Backtest of the swing rules exactly as the paper trader will run them, with Rs 50,000 and whole shares.

Rule (momentum 12-1, from research.py H1): on the last trading day of each month, rank the Nifty 50 stocks
by their return from 12 months ago to 1 month ago. Hold the top N, equal money each, bought at the next
open (first trading day of the month). Stocks that stay in the top N are kept; only changes are traded.
A stock whose single share costs more than its slot is skipped for the next-ranked one.
Note: history is split/bonus-adjusted, so old prices look cheaper than they were; skips are rarer here than live.
No leverage, delivery (CNC) only. Because the portfolio is always invested, it also holds through every
turn of the month (the other effect the research found).

Costs (delivery, discount broker): brokerage Rs 0, STT 0.1% buy and sell, stamp 0.015% buy,
NSE 0.00297%, SEBI 0.0001%, GST 18% on fees, DP charge Rs 15.93 per stock sold, slippage 0.05% per side.
Benchmark: same Rs 50,000 in all Nifty 50 stocks equally, bought once and held (no costs).
Caveat: uses today's Nifty 50 members back in time (survivorship bias flatters both lines).
"""
from __future__ import annotations

import pathlib
import pickle

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
CAPITAL = 50_000
SLIP = 0.0005


def buy_cost(v):
    fees = 0.0000297 * v + 0.000001 * v
    return 0.001 * v + 0.00015 * v + fees * 1.18 + SLIP * v


def sell_cost(v):
    fees = 0.0000297 * v + 0.000001 * v
    return 0.001 * v + fees * 1.18 + 15.93 + SLIP * v


def load():
    data = pickle.load(open(HERE / "data" / "history.pkl", "rb"))["stocks"]
    O = pd.DataFrame({k: v.Open for k, v in data.items()}).sort_index()
    C = pd.DataFrame({k: v.Close for k, v in data.items()}).sort_index()
    last = C.index.max()
    O, C = O[O.index < last], C[C.index < last]  # drop today's partial bar
    jump = (C / C.shift() - 1).abs() > 0.35
    return O.mask(jump), C.mask(jump)


def momentum(C: pd.DataFrame, i: int) -> pd.Series:
    hist = C.iloc[: i + 1]
    ok = (hist.notna().sum() >= 260) & hist.iloc[-1].notna()
    return (hist.iloc[-22] / hist.iloc[-253] - 1)[ok].dropna().sort_values(ascending=False)


def simulate(O, C, n, start="2010-01-01"):
    dates = C.index
    me = [i for i in range(260, len(dates) - 1) if dates[i].month != dates[i + 1].month and dates[i] >= pd.Timestamp(start) - pd.Timedelta(days=40)]
    cash, pos = float(CAPITAL), {}  # sym -> [qty, buy_price]
    eq, closed = [], []
    reb = {dates[i + 1]: i for i in me}
    Cf = C.ffill()  # value holdings at the last known price on days a stock has no bar
    for j in range(dates.get_loc(dates[me[0] + 1]), len(dates)):
        d = dates[j]
        if d in reb:
            s = momentum(C, reb[d])
            px = O.iloc[j]
            v0 = cash + sum(q * (px[k] if pd.notna(px[k]) else Cf.iloc[j - 1][k]) for k, (q, _) in pos.items())
            top = []
            for sym in s.index:  # first n stocks whose one share fits in a slot (held ones always kept)
                if sym in pos or (pd.notna(px[sym]) and px[sym] * (1 + 0.0012 + SLIP) <= v0 / n):
                    top.append(sym)
                if len(top) == n:
                    break
            for sym in [k for k in pos if k not in top]:  # sell dropped names
                q, bp = pos.pop(sym)
                p = px[sym] if pd.notna(px[sym]) else Cf.iloc[j - 1][sym]
                cash += q * p - sell_cost(q * p)
                closed.append((p / bp - 1, d))
            value = cash + sum(q * (px[k] if pd.notna(px[k]) else Cf.iloc[j - 1][k]) for k, (q, _) in pos.items())
            target = value / n
            for sym in top:
                if sym in pos or pd.isna(px[sym]):
                    continue
                q = int(min(target, cash) / (px[sym] * (1 + 0.0012 + SLIP)))
                if q >= 1:
                    v = q * px[sym]
                    cash -= v + buy_cost(v)
                    pos[sym] = [q, px[sym]]
        cl = Cf.iloc[j]
        eq.append((d, cash + sum(q * cl[k] for k, (q, _) in pos.items())))
    e = pd.Series(dict(eq))
    return e, pd.DataFrame(closed, columns=["ret", "date"])


def bench(C, start_date):
    c = C[C.index >= start_date]
    first = c.iloc[0]
    w = first.notna()
    rel = (c.loc[:, w].ffill() / first[w]).mean(axis=1)
    return CAPITAL * rel


def stats(e: pd.Series):
    r = e.pct_change().dropna()
    yrs = len(r) / 252
    m = e.resample("ME").last().pct_change().dropna()
    return dict(cagr=((e.iloc[-1] / e.iloc[0]) ** (1 / yrs) - 1) * 100, mdd=((e / e.cummax()) - 1).min() * 100,
                months_up=(m > 0).mean() * 100, worst_month=m.min() * 100, end=e.iloc[-1])


def main():
    O, C = load()
    rows = []
    for n in (5, 10):
        e, closed = simulate(O, C, n)
        b = bench(C, e.index[0])
        for lab, a, z in (("2010-19", "2010", "2019"), ("2020-26", "2020", "2026"), ("all", "2010", "2026")):
            es, bs = e[a:z], b[a:z]
            s, sb = stats(es / es.iloc[0] * CAPITAL), stats(bs / bs.iloc[0] * CAPITAL)
            cl = closed[(closed.date >= a) & (closed.date <= z + "-12-31")]
            yr_s, yr_b = es.resample("YE").last().pct_change(), bs.resample("YE").last().pct_change()
            rows.append(dict(N=n, period=lab, cagr=s["cagr"], bench_cagr=sb["cagr"], mdd=s["mdd"], bench_mdd=sb["mdd"],
                             months_up=s["months_up"], worst_month=s["worst_month"],
                             win_rate=(cl.ret > 0).mean() * 100, trades=len(cl),
                             years_beat=f"{int((yr_s > yr_b).sum())}/{int(yr_s.notna().sum())}",
                             end_value=s["end"]))
        if n == 5:
            yr = pd.DataFrame({"strategy": e.resample("YE").last(), "bench": b.resample("YE").last()})
            print("Year-end values, N=5 (Rs 50,000 start, Jan 2010):")
            print((yr.pct_change() * 100).round(1).dropna().T.to_string())
            e.to_pickle(HERE / "data" / "swing_bt_equity.pkl")
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print("\n" + res.round(1).to_string(index=False))
    res.to_csv(HERE / "reports" / "swing_backtest.csv", index=False)


if __name__ == "__main__":
    main()
