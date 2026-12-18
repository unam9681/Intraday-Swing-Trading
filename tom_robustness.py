"""Robustness checks for H4 turn of the month (the strongest candidate from research.py).

1. Neighbouring windows (not tuning: if only the chosen window works, the effect is fragile).
2. Year-by-year: share of years where the window beats the stock's normal 6-day return.
3. Portfolio: hold all Nifty 50 stocks equally ONLY in the window, cash otherwise, vs buy-and-hold.
4. Rest of month: are the other days worse? (where the effect comes from)
"""
import numpy as np
import pandas as pd

import research as R

O, dates = R.O, R.dates
SIDE = R.SIDE
me = [i for i in range(len(dates) - 1) if dates[i].month != dates[i + 1].month and dates[i] >= R.START]


def window(before: int, after: int):
    """before: entry at the open `before` trading days before month-end (1 = last day).
    after: exit at the open of the `after`-th trading day of the new month."""
    rows = []
    for i in me:
        e, x = i - (before - 1), i + after
        if x >= len(dates):
            break
        rows.append((O.iloc[x] / O.iloc[e] - 1).rename(dates[e]))
    df = pd.DataFrame(rows)
    n = before + after - 1
    base = (O.shift(-n) / O - 1)[O.index >= R.START].mean()
    return df, base, n


print("1) Neighbouring windows: avg per window, all stocks pooled")
print(f"{'window':<22}{'days':>5}{'gross':>8}{'vs base':>9}{'net-base':>10}{'stocks>0 net':>14}{'t':>6}   2010-19 / 2020-26 net-base")
for b, a in [(1, 3), (2, 3), (3, 3), (4, 3), (3, 2), (3, 4), (5, 5)]:
    df, base, n = window(b, a)
    ex = df.sub(base, axis=1)
    netb = ex - 2 * SIDE
    t = R.tstat(ex.mean(axis=1))
    p1 = netb[netb.index < R.SPLIT].stack().mean() * 100
    p2 = netb[netb.index >= R.SPLIT].stack().mean() * 100
    print(f"last {b} + first {a - 1:<10}{n:>5}{df.stack().mean()*100:>7.2f}%{ex.stack().mean()*100:>8.2f}%"
          f"{netb.stack().mean()*100:>9.2f}%{(netb.mean() > 0).mean()*100:>12.0f}%{t:>7.1f}   {p1:+.2f}% / {p2:+.2f}%")

print("\n2) Year by year (chosen window: last 3 + first 3 days)")
df, base, n = window(3, 4)
ex = df.sub(base, axis=1)
yr = ex.stack().groupby(level=0).mean().groupby(lambda d: d.year).mean() * 100
print("   " + "  ".join(f"{y}:{v:+.2f}" for y, v in yr.items()))
print(f"   years with positive excess (before costs): {(yr > 0).sum()} of {len(yr)}")
yr_net = yr - 2 * SIDE * 100
print(f"   years with positive excess after costs:    {(yr_net > 0).sum()} of {len(yr_net)}")

print("\n3) Portfolio: all stocks, equal weight, invested only in the window")
r_oo = (O.shift(-1) / O - 1)
inwin = pd.Series(False, index=dates)
entries, exits = set(), set()
for i in me:
    e, x = i - 2, i + 4
    if x < len(dates):
        inwin.iloc[e:x] = True
        entries.add(dates[e])
        exits.add(dates[x - 1])
ew = r_oo.mean(axis=1)
strat = ew.where(inwin, 0.0)
strat[strat.index.isin(list(entries))] -= SIDE
strat[strat.index.isin(list(exits))] -= SIDE
m = dates >= R.START
for lab, mm in (("2010-19", m & (dates < R.SPLIT)), ("2020-26", m & (dates >= R.SPLIT)), ("all", m)):
    s, b = R.perf(strat[mm], 252), R.perf(ew[mm], 252)
    print(f"   {lab}: window-only CAGR {s['cagr']:.1f}% vol {s['vol']:.1f}% Sharpe {s['sharpe']:.2f} maxDD {s['mdd']:.1f}%"
          f"  | buy&hold CAGR {b['cagr']:.1f}% vol {b['vol']:.1f}% Sharpe {b['sharpe']:.2f} maxDD {b['mdd']:.1f}%")
print(f"   time invested: {inwin[m].mean()*100:.0f}%")

print("\n4) Average daily return (equal-weight stocks), window days vs other days")
d_in, d_out = ew[m & inwin.values].mean() * 100, ew[m & ~inwin.values].mean() * 100
print(f"   window days {d_in:+.3f}%/day   other days {d_out:+.3f}%/day   ratio {d_in / d_out:.1f}x")
