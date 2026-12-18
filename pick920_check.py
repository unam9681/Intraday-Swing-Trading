"""Checks the morning picker on real 5-minute bars (last ~58 days): does it still work when you enter at
9:20 (after the first 5-minute bar) instead of the opening price, and exit at 15:15?
Picks use the walk-forward predictions from pick920.py (known at the open) and the simple gap fade."""
from __future__ import annotations

import datetime as dt
import pathlib
import pickle

import numpy as np
import pandas as pd

from intraday_feasibility import SLIP, costs

HERE = pathlib.Path(__file__).parent
PER, N = 50_000, 5


def main():
    pr = pd.read_pickle(HERE / "data" / "pick920_preds.pkl")
    m5 = pickle.load(open(HERE / "data" / "intraday_5m.pkl", "rb"))
    days = sorted({t.date() for t in next(iter(m5.values())).index} - {dt.date(2026, 12, 18)})
    by = {s: {d: g for d, g in df.groupby(df.index.date)} for s, df in m5.items()}
    rows = []
    for d in days:
        ts = pd.Timestamp(d)
        if ts not in pr.index.get_level_values(0):
            continue
        day = pr.loc[ts]
        for variant, score in (("model", day.pred), ("gap fade", -day.gap)):
            top = score.abs().sort_values(ascending=False).index[:N]
            for s in top:
                g = by.get(s, {}).get(d)
                if g is None or len(g) < 60:
                    continue
                side = int(np.sign(score[s]))
                o = g.Open.iloc[0]
                e920 = g.Close.iloc[0]  # price at 9:20 (close of the 9:15 bar)
                xs = g[g.index.time <= dt.time(15, 15)].Close.iloc[-1]
                for entry_name, e in (("open 9:15", o), ("9:20", e920)):
                    e_f, x_f = e * (1 + SLIP * side), xs * (1 - SLIP * side)
                    qty = int(PER // e_f)
                    bv, sv = (e_f * qty, x_f * qty) if side == 1 else (x_f * qty, e_f * qty)
                    gross = side * (x_f - e_f) * qty
                    rows.append(dict(day=d, variant=variant, entry=entry_name, sym=s, side=side,
                                     ret=side * (xs / e - 1), net=gross - costs(bv, sv)))
    t = pd.DataFrame(rows)
    print(f"{t.day.nunique()} days, {t.day.min()} -> {t.day.max()}, 5 stocks/day, Rs 50k each, exit 15:15\n")
    for (v, e), g in t.groupby(["variant", "entry"]):
        daily = g.groupby("day").net.sum()
        print(f"{v:<9} entry {e:<9}: total {daily.sum():+9,.0f}  per day {daily.mean():+6,.0f}  winning days {(daily > 0).mean() * 100:3.0f}%  "
              f"direction right {(g.ret > 0).mean() * 100:3.0f}%  avg move captured {g.ret.mean() * 100:+.3f}%")
    t.to_csv(HERE / "data" / "pick920_check_trades.csv", index=False)


if __name__ == "__main__":
    main()
