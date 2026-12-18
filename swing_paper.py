"""PAPER swing trading of the Nifty 50 momentum portfolio. It places NO real orders.

Rule (tested in swing_backtest.py, research.py H1):
  At each month-end close, rank Nifty 50 stocks by return from 12 months ago to 1 month ago.
  Hold the top 10 with equal money (Rs 50,000 start -> about Rs 5,000 each, whole shares only;
  a stock whose single share costs more than its slot is skipped and the next-ranked stock is used).
  Trades happen at the OPEN of the first trading day of the month; stocks that stay in the top 10 are kept.
  Delivery (CNC), no leverage. Costs: STT 0.1% each side, stamp, NSE/SEBI fees, GST, Rs 15.93 DP charge
  per stock sold, 0.05% slippage per side.
Benchmark: the same Rs 50,000 put in the Nifty 50 index on the start day.

Run once a day after the close (the scheduled task does it at 16:00). It catches up on missed days.
Outputs: reports/swing_dashboard.html, data/swing/state.json (portfolio, trades, daily values).
Educational tool, not investment advice.
"""
from __future__ import annotations

import datetime as dt
import html
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yfinance as yf  # noqa: E402

from swing_backtest import buy_cost, sell_cost, SLIP  # noqa: E402  (same costs as the backtest)

CAPITAL, N_HOLD = 50_000, 10
STATE = HERE / "data" / "swing" / "state.json"
DASH = HERE / "reports" / "swing_dashboard.html"
# swing_backtest.py, N=10, Jan 2010 - Dec 2026 (today's members, so both lines are flattered)
BACKTEST = dict(cagr=27.6, bench_cagr=22.4, cagr_recent=29.8, bench_recent=17.8, mdd=-44.8, months_up=70, win=58, years_beat="8/16")


def now_ist() -> pd.Timestamp:
    return pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)


def fetch(symbols: list[str]):
    raw = yf.download([s + ".NS" for s in symbols] + ["^NSEI"], period="2y", interval="1d", auto_adjust=False,
                      actions=True, group_by="ticker", progress=False, threads=True)
    f = {}
    for k in ("Open", "Close", "Adj Close", "Stock Splits"):
        f[k] = pd.DataFrame({s: raw[s + ".NS"][k] for s in symbols if s + ".NS" in raw.columns.get_level_values(0)})
    nifty = raw["^NSEI"]["Close"].dropna()
    idx = f["Close"].dropna(how="all").index
    f = {k: v.reindex(idx) for k, v in f.items()}
    if now_ist().time() < dt.time(15, 40):  # today's bar is not final yet
        keep = idx[idx.date < now_ist().date()]
        f = {k: v.loc[keep] for k, v in f.items()}
    return f, nifty


def ranking(adj: pd.DataFrame, i: int) -> pd.Series:
    """Momentum 12-1 on the close of row i, same as the backtest."""
    hist = adj.iloc[: i + 1]
    ok = (hist.notna().sum() >= 253) & hist.iloc[-1].notna()
    return (hist.iloc[-22] / hist.iloc[-253] - 1)[ok].dropna().sort_values(ascending=False)


def new_state(day: pd.Timestamp, nifty_px: float) -> dict:
    return dict(start=str(day.date()), start_nifty=nifty_px, cash=float(CAPITAL), positions={}, done_months=[],
                last_day=None, trades=[], equity=[])


def choose(rank: pd.Series, prices: pd.Series, held: set, slot: float) -> list[str]:
    """First N_HOLD stocks in momentum order that one share fits in a slot (held stocks always fit)."""
    out = []
    for s in rank.index:
        px = prices.get(s, np.nan)
        if s in held or (pd.notna(px) and px * (1 + 0.0012 + SLIP) <= slot):
            out.append(s)
        if len(out) == N_HOLD:
            break
    return out


def rebalance(st: dict, day, prices: pd.Series, rank: pd.Series, when: str):
    value0 = st["cash"] + sum(p["qty"] * float(prices.get(k, p["last"])) if pd.notna(prices.get(k, np.nan)) else p["qty"] * p["last"]
                              for k, p in st["positions"].items())
    top = choose(rank, prices, set(st["positions"]), value0 / N_HOLD)
    skipped = [s for s in rank.index[: rank.index.get_loc(top[-1]) + 1] if s not in top] if top else []
    for sym in skipped:
        st["trades"].append(dict(date=str(day.date()), when=when, action="SKIP", sym=sym, qty=0,
                                 price=round(float(prices.get(sym, 0) or 0), 2), cost=0, pnl=0,
                                 note=f"one share costs more than the Rs {value0 / N_HOLD:,.0f} slot; next-ranked stock used"))
    for sym in [k for k in st["positions"] if k not in top]:
        p = st["positions"].pop(sym)
        px = float(prices.get(sym, np.nan))
        if np.isnan(px):
            px = p["last"]
        v = p["qty"] * px
        c = sell_cost(v)
        st["cash"] += v - c
        st["trades"].append(dict(date=str(day.date()), when=when, action="SELL", sym=sym, qty=p["qty"], price=round(px, 2),
                                 cost=round(c, 2), pnl=round(v - c - p["qty"] * p["buy_price"] - p["buy_cost"], 2)))
    value = st["cash"] + sum(p["qty"] * float(prices.get(k, p["last"])) for k, p in st["positions"].items())
    target = value / N_HOLD
    for sym in top:
        if sym in st["positions"] or np.isnan(prices.get(sym, np.nan)):
            continue
        px = float(prices[sym])
        q = int(min(target, st["cash"]) / (px * (1 + 0.0012 + SLIP)))
        if q < 1:
            continue
        v = q * px
        c = buy_cost(v)
        st["cash"] -= v + c
        st["positions"][sym] = dict(qty=q, buy_price=px, buy_cost=c, buy_date=str(day.date()), last=px)
        st["trades"].append(dict(date=str(day.date()), when=when, action="BUY", sym=sym, qty=q, price=round(px, 2),
                                 cost=round(c, 2), pnl=0))


def apply_splits(st: dict, splits: pd.DataFrame, day):
    for sym, p in st["positions"].items():
        r = splits.at[day, sym] if sym in splits.columns else 0
        if pd.notna(r) and r and r != 1 and str(day.date()) > p["buy_date"]:
            p["qty"] = int(round(p["qty"] * r))
            p["buy_price"] /= r


def update() -> dict:
    from nifty_scanner import get_constituents

    syms = list(get_constituents().Symbol)
    f, nifty = fetch(syms)
    O, C, A, S = f["Open"], f["Close"], f["Adj Close"], f["Stock Splits"].fillna(0)
    dates = C.index
    if STATE.exists():
        st = json.loads(STATE.read_text())
    else:  # first run: build the portfolio at the latest close, then rebalance monthly from next month
        d0 = dates[-1]
        st = new_state(d0, float(nifty.asof(d0)))
        rebalance(st, d0, C.iloc[-1], ranking(A, len(dates) - 1), "start, at the close")
        st["done_months"].append(d0.strftime("%Y-%m"))
        st["last_day"] = str(d0.date())
        st["equity"].append(dict(date=str(d0.date()), value=round(st["cash"] + sum(p["qty"] * p["last"] for p in st["positions"].values()), 2),
                                 nifty=CAPITAL))
    last = pd.Timestamp(st["last_day"])
    for j in range(len(dates)):
        d = dates[j]
        if d <= last:
            continue
        apply_splits(st, S, d)
        mk = d.strftime("%Y-%m")
        if j > 0 and dates[j - 1].month != d.month and mk not in st["done_months"]:
            rebalance(st, d, O.iloc[j], ranking(A, j - 1), "month start, at the open")
            st["done_months"].append(mk)
        for k, p in st["positions"].items():
            if pd.notna(C.iloc[j].get(k, np.nan)):
                p["last"] = float(C.iloc[j][k])
        value = st["cash"] + sum(p["qty"] * p["last"] for p in st["positions"].values())
        st["equity"].append(dict(date=str(d.date()), value=round(value, 2),
                                 nifty=round(CAPITAL * float(nifty.asof(d)) / st["start_nifty"], 2)))
        st["last_day"] = str(d.date())
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, indent=1))
    return dict(st=st, rank=ranking(A, len(dates) - 1), C=C)


# ------------------------------------------------------------------------------- dashboard
def rs(x: float, sign: bool = True) -> str:
    s = f"{abs(x):,.0f}"
    if not sign:
        return f"&#8377;{s}"
    return f"{'&minus;' if x < -0.5 else '+' if x > 0.5 else ''}&#8377;{s}"


def cls(x: float) -> str:
    return "pos" if x > 0.5 else "neg" if x < -0.5 else ""


def chart(eq: list[dict]) -> str:
    if len(eq) < 2:
        return '<p class="muted">The chart appears after the second day of paper trading.</p>'
    W, H, P, R = 760, 230, 40, 175
    vals = [e["value"] for e in eq] + [e["nifty"] for e in eq]
    lo, hi = min(vals), max(vals)
    pad = max((hi - lo) * 0.12, 400)
    lo, hi = lo - pad, hi + pad
    X = lambda i: P + i * (W - P - R) / (len(eq) - 1)
    Y = lambda v: H - 28 - (v - lo) * (H - 28 - 14) / (hi - lo)
    out = [f'<svg viewBox="0 0 {W} {H}" class="eq" role="img" aria-label="Paper portfolio vs Nifty 50, value by day">']
    for v in np.linspace(lo + pad, hi - pad, 3):
        out.append(f'<line x1="{P}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="grid"/>'
                   f'<text x="{P - 6}" y="{Y(v) + 4:.1f}" class="axis" text-anchor="end">{v / 1000:.1f}k</text>')
    out.append(f'<text x="{P}" y="{H - 8}" class="axis">{eq[0]["date"]}</text>'
               f'<text x="{W - R}" y="{H - 8}" class="axis" text-anchor="end">{eq[-1]["date"]}</text>')
    ends = []
    for key, c, name in (("nifty", "s2", "Nifty 50"), ("value", "s1", "Momentum 10")):
        pts = " ".join(f"{X(i):.1f},{Y(e[key]):.1f}" for i, e in enumerate(eq))
        out.append(f'<polyline points="{pts}" class="ln {c}"/>')
        ends.append([Y(eq[-1][key]), c, name, eq[-1][key]])
    ends.sort()
    if abs(ends[0][0] - ends[1][0]) < 16:  # keep end labels apart
        ends[0][0] -= 8
        ends[1][0] += 8
    for y, c, name, v in ends:
        out.append(f'<text x="{W - R + 8}" y="{y + 4:.1f}" class="lab">{name} &#8377;{v:,.0f}</text>')
    for i, e in enumerate(eq):  # hover targets: one column per day
        w = (W - P - R) / max(len(eq) - 1, 1)
        out.append(f'<rect x="{X(i) - w / 2:.1f}" y="0" width="{w:.1f}" height="{H - 28}" fill="transparent">'
                   f'<title>{e["date"]}\nMomentum 10: &#8377;{e["value"]:,.0f}\nNifty 50: &#8377;{e["nifty"]:,.0f}</title></rect>')
    out.append("</svg>")
    return "".join(out)


def dashboard(r: dict):
    st, rank, C = r["st"], r["rank"], r["C"]
    eq = st["equity"]
    value, nifty_v = eq[-1]["value"], eq[-1]["nifty"]
    invested = sum(p["qty"] * p["last"] for p in st["positions"].values())
    pos_rank = {s: i + 1 for i, s in enumerate(rank.index)}
    lastpx = C.ffill().iloc[-1]
    chosen = choose(rank, lastpx, set(st["positions"]), (st["cash"] + sum(p["qty"] * p["last"] for p in st["positions"].values())) / N_HOLD)
    rows = ""
    for sym, p in sorted(st["positions"].items(), key=lambda kv: pos_rank.get(kv[0], 99)):
        pnl = p["qty"] * (p["last"] - p["buy_price"])
        pct = (p["last"] / p["buy_price"] - 1) * 100
        rk = pos_rank.get(sym, "&ndash;")
        keep = "keep" if sym in chosen else "would be sold"
        rows += (f"<tr><td><b>{sym}</b></td><td class='num'>{p['qty']}</td><td>{p['buy_date']}</td>"
                 f"<td class='num'>{p['buy_price']:,.2f}</td><td class='num'>{p['last']:,.2f}</td>"
                 f"<td class='num'>{rs(p['qty'] * p['last'], False)}</td><td class='num {cls(pnl)}'>{rs(pnl)} ({pct:+.1f}%)</td>"
                 f"<td class='num'>{rk}</td><td>{keep}</td></tr>")
    held = set(st["positions"])
    would_buy = [s for s in chosen if s not in held]
    closed = [t for t in st["trades"] if t["action"] == "SELL"]
    wins = sum(t["pnl"] > 0 for t in closed)
    trows = "".join(
        f"<tr><td>{t['date']}</td><td>{t['action']}</td><td><b>{t['sym']}</b></td><td class='num'>{t['qty'] or '&ndash;'}</td>"
        f"<td class='num'>{t['price']:,.2f}</td><td class='num'>{rs(t['cost'], False)}</td>"
        f"<td class='num {cls(t['pnl'])}'>{rs(t['pnl']) if t['action'] == 'SELL' else '&ndash;'}</td>"
        f"<td class='muted'>{html.escape(t.get('note', t['when']))}</td></tr>" for t in st["trades"][::-1][:60])
    today = now_ist().date()
    nm = (today.replace(day=1) + dt.timedelta(days=32)).replace(day=1)
    days = len(eq)
    verdict = ("Too early to judge. A monthly strategy needs at least 12 months of paper results."
               if days < 250 else
               "Behind the Nifty 50 on paper: just holding the index would have done better." if value < nifty_v else
               "Ahead of the Nifty 50 on paper so far.")

    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Paper swing &middot; Nifty 50 momentum</title>
<style>
:root{{--bg:#f7f7f5;--card:#fff;--ink:#1d1d1b;--muted:#6b6b66;--line:#e4e4df;--pos:#1a7f4b;--neg:#b3261e;--s1:#257de0;--s2:#f47230;--warn:#fff4d6;--warnb:#e0b54a}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151514;--card:#1f1f1d;--ink:#ecece8;--muted:#a3a39c;--line:#34342f;--pos:#4cc38a;--neg:#ff7b72;--s1:#338ced;--s2:#e76624;--warn:#3a2f12;--warnb:#9c7a22}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:1180px;margin:0 auto;padding:20px}}h1{{font-size:22px;margin:0}}h2{{font-size:16px;margin:0 0 10px}}a{{color:var(--s1)}}
.banner{{background:var(--warn);border:1px solid var(--warnb);border-radius:8px;padding:10px 14px;margin:12px 0 16px}}
.sub,.muted{{color:var(--muted)}}.sub{{margin-top:4px}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:16px}}
.tile,.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}}
.tile .k{{color:var(--muted);font-size:12px}}.tile .v{{font-size:24px;font-weight:650;margin-top:2px;font-variant-numeric:tabular-nums}}
.card{{margin-bottom:16px;overflow-x:auto}}table{{border-collapse:collapse;width:100%}}
th,td{{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);white-space:nowrap}}th{{font-size:12px;color:var(--muted);font-weight:600}}
.num{{text-align:right;font-variant-numeric:tabular-nums}}.pos{{color:var(--pos)}}.neg{{color:var(--neg)}}
.grid2{{display:grid;grid-template-columns:3fr 2fr;gap:16px}}@media (max-width:860px){{.grid2{{grid-template-columns:1fr}}}}
.eq{{width:100%;height:auto}}.eq .ln{{fill:none;stroke-width:2}}.eq .s1{{stroke:var(--s1)}}.eq .s2{{stroke:var(--s2)}}
.eq .grid{{stroke:var(--line)}}.eq .axis{{fill:var(--muted);font-size:12px}}.eq .lab{{fill:var(--ink);font-size:12px}}
.legend{{display:flex;gap:16px;font-size:12px;color:var(--muted);margin-bottom:4px}}.sw{{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin-right:6px}}
ul{{margin:6px 0 0;padding-left:18px}}li{{margin:3px 0}}
</style></head><body><main>
<div class="muted"><a href="paper_dashboard.html">Intraday paper</a> &middot; <b>Swing paper</b></div>
<h1>Paper swing trading &middot; Nifty 50 momentum, 10 stocks</h1>
<div class="sub">Started {st['start']} &middot; last close {st['last_day']} &middot; updated {now_ist():%d %b %H:%M} IST &middot; next rebalance at the open on the first trading day of {nm:%B %Y}</div>
<div class="banner"><b>Paper only: no real orders are sent.</b> Prices are Yahoo Finance daily closes. In the 2010&ndash;2026 backtest this rule made about {BACKTEST['cagr']}% a year against {BACKTEST['bench_cagr']}% for holding all Nifty 50 stocks,
but it beat them in only {BACKTEST['years_beat']} calendar years and once fell {abs(BACKTEST['mdd']):.0f}% from a peak. Educational, not investment advice.</div>
<div class="tiles">
<div class="tile"><div class="k">Paper portfolio</div><div class="v {cls(value - CAPITAL)}">{rs(value, False)}</div><div class="muted">{(value / CAPITAL - 1) * 100:+.2f}% since start</div></div>
<div class="tile"><div class="k">Same money in Nifty 50</div><div class="v {cls(nifty_v - CAPITAL)}">{rs(nifty_v, False)}</div><div class="muted">{(nifty_v / CAPITAL - 1) * 100:+.2f}% since start</div></div>
<div class="tile"><div class="k">Ahead of / behind Nifty</div><div class="v {cls(value - nifty_v)}">{rs(value - nifty_v)}</div><div class="muted">{days} trading day{'s' if days != 1 else ''} so far</div></div>
<div class="tile"><div class="k">Invested / cash</div><div class="v">{rs(invested, False)}</div><div class="muted">cash {rs(st['cash'], False)}</div></div>
</div>
<div class="card"><h2>Holdings</h2><table>
<tr><th>Stock</th><th class="num">Qty</th><th>Bought</th><th class="num">Buy price</th><th class="num">Last close</th><th class="num">Value</th>
<th class="num">P&amp;L</th><th class="num">Momentum rank now</th><th>If the month ended today</th></tr>{rows}</table>
<p class="muted">{'Would buy if the month ended today: <b>' + ', '.join(would_buy) + '</b>.' if would_buy else 'If the month ended today, the holdings would not change.'}
Changes only happen at the monthly rebalance.</p></div>
<div class="grid2">
<div class="card"><h2>Paper portfolio vs Nifty 50</h2>
<div class="legend"><span><span class="sw" style="background:var(--s1)"></span>Momentum 10 (paper)</span><span><span class="sw" style="background:var(--s2)"></span>Nifty 50, same &#8377;50,000</span></div>
{chart(eq)}<p><b>{verdict}</b></p></div>
<div class="card"><h2>Rules being tested</h2><ul>
<li>&#8377;50,000, no leverage, delivery only.</li>
<li>At each month-end close, rank Nifty 50 stocks by return from 12 months ago to 1 month ago.</li>
<li>Hold the top {N_HOLD}, about &#8377;{CAPITAL // N_HOLD:,} each, whole shares; a stock whose one share costs more than that is skipped for the next-ranked one. Trade at the next open; keep stocks that stay in the chosen {N_HOLD}.</li>
<li>Full delivery costs: STT, stamp duty, fees, GST, &#8377;15.93 DP charge per sale, 0.05% slippage.</li></ul>
<p class="muted">Closed positions so far: {len(closed)}, {wins} profitable{f' ({wins / len(closed) * 100:.0f}%)' if closed else ''}. Backtest: {BACKTEST['win']}% of positions profitable, {BACKTEST['months_up']}% of months up.</p></div>
</div>
<div class="card"><h2>Paper trades</h2><table><tr><th>Date</th><th>Action</th><th>Stock</th><th class="num">Qty</th><th class="num">Price</th><th class="num">Costs</th><th class="num">P&amp;L</th><th>Note</th></tr>
{trows}</table></div>
</main></body></html>"""
    DASH.parent.mkdir(parents=True, exist_ok=True)
    DASH.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    r = update()
    dashboard(r)
    st = r["st"]
    print(f"{st['last_day']}: portfolio Rs {st['equity'][-1]['value']:,.0f}, Nifty Rs {st['equity'][-1]['nifty']:,.0f}, "
          f"{len(st['positions'])} holdings, cash Rs {st['cash']:,.0f}")
    from publish import publish
    print("publish:", publish("swing: daily update", force=True))
    if "--open" in sys.argv:
        import os
        os.startfile(DASH)
