"""Robustness checks on backtest.py:
1. ADR lead: does a bigger ADR-vs-India gap clear intraday costs? (thresholds 1/2/3%)
2. Breakout setups: same-day stop handled leniently (stop on entry day only if it CLOSES below).
3. Streak fade long: longer streaks (4, 5 days).
"""
import pathlib
import pickle

import numpy as np
import pandas as pd

import backtest as bt

HERE = pathlib.Path(__file__).parent
data = pickle.load(open(HERE / "data" / "history.pkl", "rb"))
raw = data["stocks"]
stocks = {k: bt.Stock(k, v) for k, v in raw.items()}


def summ(tr, cost, label):
    if not tr:
        print(f"{label:<44} no trades")
        return
    df = pd.DataFrame(tr, columns=["sym", "e", "x", "side", "en", "ex", "bars", "intra"])
    df["net"] = df.side * (df.ex / df.en - 1) - cost
    for per, g in (("2010-19", df[df.e < bt.SPLIT]), ("2020-26", df[df.e >= bt.SPLIT])):
        w, l = g.net[g.net > 0].sum(), -g.net[g.net < 0].sum()
        t = g.net.mean() / g.net.std() * np.sqrt(len(g)) if len(g) > 1 else np.nan
        print(f"{label:<44}{per:<9}{len(g):>6}  avg net {g.net.mean()*100:+.3f}%  PF {w/l if l else np.nan:.2f}  t(net) {t:+.1f}")


print("== ADR lead, threshold on ADR-minus-India move ==")
for th in (0.01, 0.02, 0.03):
    out = []
    for sym, tk in [(a, b) for a, b in data["adr_map"].items() if a in raw]:
        d = raw[sym]
        ind = pd.DataFrame({"O": d.Open, "C": d.Close})
        ind["r"] = ind.C.pct_change()
        a = data["adrs"][tk].Close.pct_change().rename("ar")
        j = ind.join(a, how="left")
        j["ex"] = j.ar - j.r
        j["nO"], j["nC"], j["nd"] = j.O.shift(-1), j.C.shift(-1), j.index.to_series().shift(-1)
        j["gap"] = j.nO / j.C - 1
        j = j[(j.index >= bt.START) & j.ex.notna() & j.nO.notna() & (j.r.abs() < 0.35)]
        for _, row in j.iterrows():
            if abs(row.ex) > th:
                out.append((sym, row.nd, row.nd, int(np.sign(row.ex)), row.nO, row.nC, 0, True))
    summ(out, bt.COST_INTRADAY, f"ADR lead |excess| > {th:.0%}")

# how much of the ADR signal is already in the opening gap?
allj = []
for sym, tk in [(a, b) for a, b in data["adr_map"].items() if a in raw]:
    d = raw[sym]
    j = pd.DataFrame({"O": d.Open, "C": d.Close})
    j["r"] = j.C.pct_change()
    j = j.join(data["adrs"][tk].Close.pct_change().rename("ar"), how="left")
    j["ex"] = j.ar - j.r
    j["gap"] = j.O.shift(-1) / j.C - 1
    j["day"] = j.C.shift(-1) / j.O.shift(-1) - 1
    allj.append(j[(j.index >= bt.START)].dropna())
allj = pd.concat(allj)
print(f"corr(ADR excess, next opening gap) = {allj.ex.corr(allj.gap):.2f};  corr(ADR excess, next open->close) = {allj.ex.corr(allj.day):.2f}")


def run_long_lenient(s, sig, stop, max_days, entry_level):
    trades, i = [], s.valid_from
    while i < s.n - 2:
        if not sig[i]:
            i += 1
            continue
        e = i + 1
        lvl = entry_level[i]
        if s.H[e] < lvl:
            i += 1
            continue
        px, stp, j = max(s.O[e], lvl), stop[i], e
        while True:
            if j == e and s.C[j] <= stp:
                x, xpx = j, s.C[j]
                break
            if j > e and s.L[j] <= stp:
                x, xpx = j, min(s.O[j], stp)
                break
            if j - e + 1 >= max_days or j + 1 >= s.n:
                x = min(j + 1, s.n - 1)
                xpx = s.O[x]
                break
            j += 1
        trades.append((s.sym, s.dates[e], s.dates[x], 1, px, xpx, x - e, False))
        i = x
    return trades


print("\n== Breakouts, lenient same-day stop ==")
for name in ("nr7", "inside", "squeeze"):
    tr = []
    for s in stocks.values():
        with np.errstate(invalid="ignore"):
            tr += run_long_lenient(s, getattr(s, name), s.L, 5, s.H)
    summ(tr, bt.COST_DELIVERY, f"{name} (lenient stop)")

print("\n== Streak fade long, longer streaks ==")
for k in (3, 4, 5):
    tr = []
    for s in stocks.values():
        tr += bt.run_long(s, s.streak <= -k, exit_fn=lambda j, s=s: s.C[j] > s.C[j - 1], max_days=5)
    summ(tr, bt.COST_DELIVERY, f"streak <= -{k}")
