"""Search for a Nifty 50 setup that survives costs, out-of-sample data and breadth checks.

Five hypotheses, parameters fixed from published research BEFORE testing (no tuning):
  H1 Momentum 12-1       monthly: hold the 10 stocks with the highest return from 12 months to 1 month ago.
  H2 Low volatility      monthly: hold the 10 stocks with the lowest 1-year daily volatility.
  H3 52-week-high        monthly: hold the 10 stocks closest to their 52-week high.
  H4 Turn of the month   each stock: buy at the open 3 trading days before month-end,
                         sell at the open of the 4th trading day of the new month.
  H5 200-day trend filter each stock: hold while the close is above the 200-day average, else cash.

Execution: decide on a close, trade at the next open. Costs: 0.17% per side (0.34% round trip,
NSE delivery + slippage). Benchmark: equal-weight all Nifty 50 stocks with data, no costs.

A setup 'works' only if ALL hold:
  1. Net of costs it beats the benchmark in 2010-19 AND in 2020-26 (return for H1-H4,
     risk-adjusted Sharpe for H5, which aims to cut risk rather than add return).
  2. Overall t-statistic of its excess return > 2.6 (5% level, Bonferroni-corrected for 5 tests).
  3. Breadth: H1-H3: the top fifth of stocks beats the bottom fifth in both periods.
              H4-H5: the rule helps at least 70% of individual stocks.
"""
from __future__ import annotations

import html
import pathlib
import pickle

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
SIDE = 0.0017
START, SPLIT = pd.Timestamp("2010-01-01"), pd.Timestamp("2020-01-01")
N_HOLD = 10

data = pickle.load(open(HERE / "data" / "history.pkl", "rb"))["stocks"]
O = pd.DataFrame({k: v.Open for k, v in data.items()}).sort_index()
C = pd.DataFrame({k: v.Close for k, v in data.items()}).sort_index()
H = pd.DataFrame({k: v.High for k, v in data.items()}).sort_index()
# bad-data guard
jump = (C / C.shift() - 1).abs() > 0.35
C, O, H = C.mask(jump), O.mask(jump), H.mask(jump)
dates = C.index
ret_d = C.pct_change(fill_method=None)


def perf(r: pd.Series, per_year: float) -> dict:
    r = r.dropna()
    if len(r) < 3:
        return dict(cagr=np.nan, vol=np.nan, sharpe=np.nan, mdd=np.nan)
    eq = (1 + r).cumprod()
    yrs = len(r) / per_year
    vol = r.std() * np.sqrt(per_year)
    return dict(cagr=(eq.iloc[-1] ** (1 / yrs) - 1) * 100, vol=vol * 100,
                sharpe=r.mean() * per_year / vol if vol > 0 else np.nan,
                mdd=((eq / eq.cummax()) - 1).min() * 100)


def tstat(x: pd.Series) -> float:
    x = x.dropna()
    return x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 2 and x.std() > 0 else np.nan


# ---------- monthly cross-sectional portfolios (H1-H3) ----------
month_end_idx = [i for i in range(260, len(dates) - 1) if dates[i].month != dates[i + 1].month and dates[i] >= START - pd.Timedelta(days=40)]


def scores(kind: str, i: int) -> pd.Series:
    hist = C.iloc[: i + 1]
    ok = hist.notna().sum() >= 260
    ok &= hist.iloc[-1].notna()
    if kind == "mom":
        s = hist.iloc[-22] / hist.iloc[-253] - 1
    elif kind == "lowvol":
        s = -ret_d.iloc[i - 251: i + 1].std()
    elif kind == "hi52":
        s = hist.iloc[-1] / H.iloc[i - 251: i + 1].max()
    return s[ok].dropna()


def cross_section(kind: str):
    rows, prev = [], set()
    for a, b in zip(month_end_idx[:-1], month_end_idx[1:]):
        if b + 1 >= len(dates):
            break
        s = scores(kind, a)
        if len(s) < 25:
            continue
        r_all = (O.iloc[b + 1] / O.iloc[a + 1] - 1)[s.index].fillna(0)
        top = set(s.nlargest(N_HOLD).index)
        changed = len(top - prev) if prev else N_HOLD
        cost = SIDE * (changed / N_HOLD) * (2 if prev else 1)
        q = pd.qcut(s.rank(method="first"), 5, labels=False)
        rows.append(dict(date=dates[a + 1], strat=r_all[list(top)].mean() - cost, gross=r_all[list(top)].mean(),
                         bench=r_all.mean(), turnover=changed / N_HOLD,
                         **{f"q{k + 1}": r_all[q[q == k].index].mean() for k in range(5)}))
        prev = top
    df = pd.DataFrame(rows).set_index("date")
    return df[df.index >= START]


# ---------- per-stock timing rules (H4, H5) ----------
def turn_of_month():
    rows = []
    me = [i for i in range(len(dates) - 1) if dates[i].month != dates[i + 1].month and dates[i] >= START]
    for i in me:
        e, x = i - 2, i + 4  # open of 3rd-last day -> open of 4th day of new month
        if x >= len(dates):
            break
        r = O.iloc[x] / O.iloc[e] - 1
        rows.append(r.rename(dates[e]))
    tom = pd.DataFrame(rows)
    # unconditional 6-day open-to-open return of each stock over the same sample
    six = (O.shift(-6) / O - 1)[O.index >= START]
    base = six.mean()
    return tom, base


def trend_filter():
    sma = C.rolling(200).mean()
    pos = (C > sma).astype(float).where(sma.notna())
    r_oo = O.shift(-1) / O - 1                      # open t -> open t+1
    held = pos.shift(1)                             # decided at close t-1, executed at open t
    switches = held.diff().abs().fillna(0)
    strat = held * r_oo - switches * SIDE
    mask = dates >= START
    return strat[mask], r_oo.where(held.notna())[mask]


def main():
    out = {}
    for key, name in (("mom", "H1 Momentum 12-1"), ("lowvol", "H2 Low volatility"), ("hi52", "H3 Near 52-week high")):
        df = cross_section(key)
        ex = df.strat - df.bench
        res = {"name": name, "kind": "portfolio", "df": df}
        for lab, g in (("2010-19", df[df.index < SPLIT]), ("2020-26", df[df.index >= SPLIT])):
            res[lab] = dict(s=perf(g.strat, 12), b=perf(g.bench, 12), excess=(g.strat - g.bench).mean() * 1200,
                            q5_q1=(g.q5 - g.q1).mean() * 1200, beat=((g.strat > g.bench).mean() * 100))
        res["t"] = tstat(ex)
        res["turnover"] = df.turnover.mean() * 100
        res["quint"] = [df[f"q{k}"].mean() * 1200 for k in range(1, 6)]
        p1, p2 = res["2010-19"], res["2020-26"]
        res["gates"] = [p1["excess"] > 0 and p2["excess"] > 0, res["t"] > 2.6, p1["q5_q1"] > 0 and p2["q5_q1"] > 0]
        out[key] = res

    tom, base = turn_of_month()
    net = tom - 2 * SIDE
    exc = tom.sub(base, axis=1)  # gross vs unconditional 6-day return
    res = {"name": "H4 Turn of the month", "kind": "timing"}
    for lab, g, ge in (("2010-19", net[net.index < SPLIT], exc[exc.index < SPLIT]),
                       ("2020-26", net[net.index >= SPLIT], exc[exc.index >= SPLIT])):
        res[lab] = dict(avg_gross=(g + 2 * SIDE).stack().mean() * 100, avg_net=g.stack().mean() * 100,
                        excess=ge.stack().mean() * 100, net_minus_base=(g.sub(base, axis=1)).stack().mean() * 100)
    pooled = exc.mean(axis=1)  # each month's average excess across stocks
    res["t"] = tstat(pooled)
    per_stock = (net.sub(base, axis=1)).mean()
    res["breadth"] = (per_stock > 0).mean() * 100
    res["breadth_gross"] = (exc.mean() > 0).mean() * 100
    res["gates"] = [res["2010-19"]["net_minus_base"] > 0 and res["2020-26"]["net_minus_base"] > 0,
                    res["t"] > 2.6, res["breadth"] >= 70]
    out["tom"] = res

    strat, bh = trend_filter()
    res = {"name": "H5 200-day trend filter", "kind": "trend"}
    sh_better, dd_better = [], []
    for s in strat.columns:
        a, b = perf(strat[s].dropna(), 252), perf(bh[s].dropna(), 252)
        if not np.isnan(a["sharpe"]) and not np.isnan(b["sharpe"]):
            sh_better.append(a["sharpe"] > b["sharpe"])
            dd_better.append(a["mdd"] > b["mdd"])
    ew_s, ew_b = strat.mean(axis=1), bh.mean(axis=1)
    for lab, m in (("2010-19", strat.index < SPLIT), ("2020-26", strat.index >= SPLIT)):
        res[lab] = dict(s=perf(ew_s[m], 252), b=perf(ew_b[m], 252))
    res["breadth"] = np.mean(sh_better) * 100
    res["breadth_dd"] = np.mean(dd_better) * 100
    # t-stat of Sharpe difference via monthly excess of risk-matched returns
    vol_ratio = ew_b.std() / ew_s.std()
    res["t"] = tstat((ew_s * vol_ratio - ew_b).resample("ME").sum())
    p1, p2 = res["2010-19"], res["2020-26"]
    res["gates"] = [p1["s"]["sharpe"] > p1["b"]["sharpe"] and p2["s"]["sharpe"] > p2["b"]["sharpe"],
                    res["t"] > 2.6, res["breadth"] >= 70]
    out["trend"] = res

    pickle.dump(out, open(HERE / "data" / "research_results.pkl", "wb"))
    for k, r in out.items():
        print(f"\n== {r['name']}  gates={r['gates']}  t={r['t']:.2f}")
        for lab in ("2010-19", "2020-26"):
            print(f"  {lab}: {r[lab]}")
        for extra in ("quint", "turnover", "breadth", "breadth_gross", "breadth_dd"):
            if extra in r:
                print(f"  {extra}: {np.round(r[extra], 2)}")


if __name__ == "__main__":
    main()
