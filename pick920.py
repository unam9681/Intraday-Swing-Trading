"""Can the history (previous day, month, year) plus the opening tell us which Nifty 50 stocks to trade
intraday each morning? Honest walk-forward test on daily data 2009-2026.

Each morning, for every stock, using ONLY what is known at the open:
  gap, gap vs the market's gap, gap scaled by the stock's normal range, the market's own gap,
  yesterday's return / range / close location / volume surge, 5-day, 20-day and 1-year returns,
  distance from the 52-week high, turn-of-month and Monday flags.
Target: the open-to-close return of that day (what an intraday trade would capture).
Model: ridge regression, retrained every year on all PREVIOUS years only, used on the next year.
Trade: the 5 stocks with the strongest predicted move (long if up, short if down), only when the
       predicted move beats a threshold; Rs 50,000 each; cost 0.16% per trade (NSE charges + slippage).
Entry here is the opening price; the 9:20 version is checked on 5-minute bars in pick920_check.py.
"""
from __future__ import annotations

import pathlib
import pickle

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
COST = 0.0016
PER = 50_000
FEATS = ["gap", "rel_gap", "gap_z", "mkt_gap", "r1", "rng1", "cl1", "vol1", "r5", "r20", "r250", "d52", "tom", "mon"]


def panel():
    h = pickle.load(open(HERE / "data" / "history.pkl", "rb"))["stocks"]
    f = {k: pd.DataFrame({s: d[k] for s, d in h.items()}) for k in ("Open", "High", "Low", "Close", "Volume")}
    O, H, L, C, V = (f[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    last = C.index.max()
    O, H, L, C, V = (x.loc[x.index < last] for x in (O, H, L, C, V))  # drop today's partial bar
    pc = C.shift(1)
    X = {}
    X["gap"] = O / pc - 1
    X["mkt_gap"] = pd.DataFrame(np.repeat(X["gap"].mean(1).values[:, None], C.shape[1], 1), index=C.index, columns=C.columns)
    X["rel_gap"] = X["gap"] - X["mkt_gap"]
    atr = ((H - L) / C).rolling(20).mean().shift(1)
    X["gap_z"] = X["gap"] / atr
    X["r1"] = pc / C.shift(2) - 1
    X["rng1"] = ((H - L) / C).shift(1) / atr
    X["cl1"] = ((C - L) / (H - L)).shift(1)
    X["vol1"] = (V / V.rolling(20).mean()).shift(1)
    X["r5"] = pc / C.shift(6) - 1
    X["r20"] = pc / C.shift(21) - 1
    X["r250"] = C.shift(22) / C.shift(253) - 1
    X["d52"] = pc / H.rolling(250).max().shift(1) - 1
    idx = C.index
    ym = pd.Series(idx.to_period("M"), index=idx)
    pos = ym.groupby(ym).cumcount()
    rev = ym.groupby(ym).cumcount(ascending=False)
    tom = ((pos <= 1) | (rev <= 2)).astype(float).values
    X["tom"] = pd.DataFrame(np.repeat(tom[:, None], C.shape[1], 1), index=idx, columns=C.columns)
    X["mon"] = pd.DataFrame(np.repeat((idx.weekday == 0).astype(float)[:, None], C.shape[1], 1), index=idx, columns=C.columns)
    y = C / O - 1
    long = pd.DataFrame({k: v.stack() for k, v in X.items()})
    long["y"] = y.stack()
    long = long.replace([np.inf, -np.inf], np.nan).dropna()
    long = long[(long.gap.abs() < 0.2) & (long.y.abs() < 0.2)]
    long.index.names = ["date", "sym"]
    return long


def ridge(Xtr, ytr, lam=50.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
    Z = (Xtr - mu) / sd
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (ytr - ytr.mean()))
    return lambda X: ((X - mu) / sd) @ w + ytr.mean(), w


def walk_forward(df):
    years = sorted(df.index.get_level_values(0).year.unique())
    out = []
    for Y in years:
        if Y < 2013:
            continue
        yr = df.index.get_level_values(0).year
        tr, te = df[yr < Y], df[yr == Y]
        # winsorise features for training robustness
        lo, hi = tr[FEATS].quantile(0.01), tr[FEATS].quantile(0.99)
        Xtr = tr[FEATS].clip(lo, hi, axis=1).values
        f, w = ridge(Xtr, tr.y.clip(-0.05, 0.05).values)
        p = f(te[FEATS].clip(lo, hi, axis=1).values)
        out.append(te.assign(pred=p))
    return pd.concat(out), dict(zip(FEATS, w))


def trade(pred_df, thr, n=5):
    d = pred_df.copy()
    d["absp"] = d.pred.abs()
    d = d[d.absp > thr]
    d = d.sort_values("absp", ascending=False).groupby(level=0).head(n)
    d["side"] = np.sign(d.pred)
    d["net"] = d.side * d.y - COST
    return d


def report(t, all_days, label):
    daily = t.groupby(level=0).net.sum().reindex(all_days, fill_value=0) * PER
    traded = t.groupby(level=0).size().reindex(all_days, fill_value=0) > 0
    yr = daily.groupby(daily.index.year).sum()
    print(f"\n{label}: trades {len(t):,}, days traded {traded.mean() * 100:.0f}%, direction right {(t.side * t.y > 0).mean() * 100:.1f}%, "
          f"avg net/trade {t.net.mean() * 100:+.3f}%  (gross {(t.net + COST).mean() * 100:+.3f}%)")
    print(f"   Rs/yr on 50k: mean {yr.mean():+,.0f}  | years positive {int((yr > 0).sum())}/{len(yr)} | "
          f"winning days {(daily[traded] > 0).mean() * 100:.0f}% of traded | worst day {daily.min():+,.0f}")
    print("   by year: " + "  ".join(f"{y}:{v / 1000:+.0f}k" for y, v in yr.items()))
    return yr


def main():
    df = panel()
    print(f"{len(df):,} stock-days, {df.index.get_level_values(0).min().date()} -> {df.index.get_level_values(0).max().date()}")
    pr, w = walk_forward(df)
    print("model weights (last fit, standardised):", {k: round(v * 1e4, 1) for k, v in w.items()})
    ic = pr.groupby(level=0).apply(lambda g: g.pred.corr(g.y)).mean()
    print(f"avg daily correlation of prediction with open-to-close move (out of sample): {ic:.3f}")
    days = pr.index.get_level_values(0).unique()
    res = {}
    for thr in (0.0, 0.001, 0.0016, 0.0025, 0.004):
        res[thr] = report(trade(pr, thr), days, f"Model picks, predicted move > {thr * 100:.2f}%")
    # simple baselines
    for name, col, sgn in (("Gap fade (biggest gaps, trade against)", "gap", -1), ("Gap follow", "gap", 1)):
        b = pr.assign(pred=sgn * pr[col])
        report(trade(b, 0.0), days, name)
    rng = np.random.default_rng(1)
    report(trade(pr.assign(pred=rng.normal(size=len(pr))), 0.0), days, "Random 5 stocks, random direction")
    pr.to_pickle(HERE / "data" / "pick920_preds.pkl")


if __name__ == "__main__":
    main()
