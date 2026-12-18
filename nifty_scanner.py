"""Nifty 50 daily setup scanner (updated after the Nifty 50 backtest).

What the backtest (backtest.py, 2010 to 2026, NSE costs) found, and how the scanner uses it:
  * No setup passed every gate.
  * #14 Donchian 20 and #21 Turtle 55 breakouts were profitable but did NOT beat simply
    holding the same stocks. Shown as TREND MARKERS: they describe the stock, they are not an edge.
  * #16 RSI(2) and #17 daily streak fade: small edge before costs that delivery costs mostly
    remove. Shown as CONTEXT only.
  * #31 Turtle Soup, #12 NR7, #07 inside day, #11 squeeze and every intraday short: failed.
    Removed from the scan.

The latest backtest numbers are read from data/backtest_results.pkl when it exists, so the
labels in the report always match the most recent backtest run.

Output: reports/scan_YYYY-MM-DD.html and .csv. It describes the stocks; it does not
recommend buying or selling anything.

Run:  .venv\\Scripts\\python.exe nifty_scanner.py
"""
from __future__ import annotations

import datetime as dt
import html
import io
import pathlib
import pickle
import sys

import numpy as np
import pandas as pd
import requests
import yfinance as yf

HERE = pathlib.Path(__file__).parent
REPORTS = HERE / "reports"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

LIST_URLS = [
    "https://archives.nseindia.com/content/indices/ind_nifty50list.csv",
    "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv",
]

# id -> (atlas no, name, role, backtest id)
SETUPS = {
    "donchian20": ("#14", "Donchian 20-day breakout", "trend", "donchian20"),
    "turtle55":   ("#21", "Turtle 55-day breakout", "trend", "turtle55"),
    "rsi2":       ("#16", "RSI(2) below 10 in uptrend", "context", "rsi2"),
    "streak":     ("#17", "3+ down days in a row", "context", "streak_l"),
}


def load_evidence() -> dict:
    """Latest backtest verdict and 2020-26 numbers per setup, if the backtest has been run."""
    p = HERE / "data" / "backtest_results.pkl"
    if not p.exists():
        return {}
    res = pickle.load(open(p, "rb"))["res"]
    return {r["id"]: dict(verdict=r["verdict"], pf=r["oos"]["pf"], excess=r["oos"]["excess"],
                          trades=r["oos"]["trades"]) for r in res}


def get_constituents() -> pd.DataFrame:
    for url in LIST_URLS:
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.content.decode("utf-8", "ignore")))
            df.columns = [c.strip() for c in df.columns]
            if {"Symbol", "Company Name", "Industry"} <= set(df.columns) and len(df) >= 45:
                return df[["Symbol", "Company Name", "Industry"]]
        except Exception as exc:  # try the next source
            print(f"  list source failed ({url}): {exc}", file=sys.stderr)
    sys.exit("Could not download the Nifty 50 constituent list from NSE.")


def download(symbols: list[str]) -> dict[str, pd.DataFrame]:
    tickers = [s + ".NS" for s in symbols]
    raw = yf.download(tickers, period="2y", interval="1d", auto_adjust=True,
                      group_by="ticker", progress=False, threads=True)
    out = {}
    for s, t in zip(symbols, tickers):
        try:
            d = raw[t].dropna(subset=["Close"])
        except KeyError:
            continue
        if len(d) > 220:
            out[s] = d
    return out


def rsi(close: pd.Series, n: int) -> pd.Series:
    diff = close.diff()
    up = diff.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-diff.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def analyse(sym: str, d: pd.DataFrame, today: dt.date, market_open: bool) -> dict:
    live = None
    if d.index[-1].date() == today and market_open:
        live = d.iloc[-1]
        d = d.iloc[:-1]  # signals on completed bars only
    h, l, c = d["High"], d["Low"], d["Close"]
    last = d.iloc[-1]
    prev_c = c.iloc[-2]

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().iloc[-1]
    sma50, sma200 = c.rolling(50).mean().iloc[-1], c.rolling(200).mean().iloc[-1]
    r2 = rsi(c, 2).iloc[-1]

    streak = 0
    for v in np.sign(c.diff()).iloc[::-1]:
        if v == 0 or (streak and np.sign(streak) != v):
            break
        streak += int(v)

    sigs = []
    if last.Close > h.iloc[-21:-1].max():
        sigs.append("donchian20")
    if last.Close > h.iloc[-56:-1].max():
        sigs.append("turtle55")
    if r2 < 10 and last.Close > sma200:
        sigs.append("rsi2")
    if streak <= -3:
        sigs.append("streak")

    if last.Close > sma50 > sma200:
        trend = "Uptrend"
    elif last.Close < sma50 < sma200:
        trend = "Downtrend"
    else:
        trend = "Mixed"

    group = ("trend" if any(SETUPS[s][2] == "trend" for s in sigs)
             else "context" if sigs else "")

    status = ""
    lp = live_chg = np.nan
    if live is not None:
        lp, live_chg = live.Close, (live.Close / last.Close - 1) * 100
        up, dn = live.High > last.High, live.Low < last.Low
        status = ("above yesterday's high" if up and not dn else "below yesterday's low" if dn and not up
                  else "broke both sides" if up and dn else "inside yesterday's range")

    return dict(
        symbol=sym, group=group, trend=trend, signals=sigs,
        close=last.Close, chg_pct=(last.Close / prev_c - 1) * 100, live=lp, live_chg=live_chg,
        y_high=last.High, y_low=last.Low, atr_pct=atr / last.Close * 100, rsi2=r2, streak=streak,
        pct_200=(last.Close / sma200 - 1) * 100, status=status, bar_date=d.index[-1].date(),
    )


def fmt(x, n=2):
    return "" if pd.isna(x) else f"{x:,.{n}f}"


def write_html(rows: list[dict], meta: dict, ev: dict, path: pathlib.Path) -> None:
    e = html.escape

    def tag(s):
        num, name, role, bid = SETUPS[s]
        x = ev.get(bid)
        tip = (f"Backtest {x['verdict']}: 2020-26 profit factor {x['pf']:.2f}, "
               f"{x['excess']:+.2f}% per trade vs holding the stocks ({x['trades']} trades)") if x else "not backtested yet"
        return f'<span class="tag {role}" title="{e(tip)}">{e(num)} {e(name)}</span>'

    def table(sel, title, note):
        if not sel:
            return f'<h2>{title}</h2><p class="muted">No stock today.</p>'
        trs = ""
        for r in sel:
            live = (f'{fmt(r["live"])} <span class="{"pos" if r["live_chg"] >= 0 else "neg"}">'
                    f'({r["live_chg"]:+.2f}%)</span>') if not pd.isna(r["live"]) else "–"
            tcls = {"Uptrend": "pos", "Downtrend": "neg"}.get(r["trend"], "muted")
            trs += f"""<tr><td class="sym">{e(r['symbol'])}<div class="muted">{e(r['industry'])}</div></td>
<td class="{tcls}">{r['trend']}<div class="muted">{r['pct_200']:+.1f}% vs 200-day</div></td>
<td>{''.join(tag(s) for s in r['signals'])}</td>
<td class="n">{fmt(r['close'])}<div class="{'pos' if r['chg_pct'] >= 0 else 'neg'}">{r['chg_pct']:+.2f}%</div></td>
<td class="n">{live}</td><td class="n">{fmt(r['y_high'])}<br>{fmt(r['y_low'])}</td>
<td class="n">{fmt(r['atr_pct'], 1)}%</td><td class="n">{fmt(r['rsi2'], 0)}</td><td>{e(r['status'])}</td></tr>"""
        return f"""<h2>{title}</h2><p class="muted">{note}</p><table><thead><tr><th>Stock</th><th>Trend</th><th>Matched</th>
<th>Close</th><th>Live</th><th>Yday H / L</th><th>ATR</th><th>RSI2</th><th>Today</th></tr></thead><tbody>{trs}</tbody></table>"""

    trend_rows = [r for r in rows if r["group"] == "trend"]
    ctx_rows = [r for r in rows if r["group"] == "context"]

    def evline(bid):
        x = ev.get(bid)
        return ("not backtested yet" if not x else
                f"{x['verdict']}: profit factor {x['pf']:.2f} since 2020, {x['excess']:+.2f}% per trade vs holding the stocks")

    body = f"""
<div class="kicker">NIFTY 50 SCAN · {e(meta['when'])}</div>
<h1>Today's Nifty 50 scan</h1>
<div class="warn"><b>No setup passed the Nifty 50 backtest</b> (2010 to 2026, with NSE costs).
This page describes where each stock stands. It is not a list of trades with a proven edge.</div>
<p>Based on the completed bar of <b>{e(str(meta['bar_date']))}</b>. {e(meta['live_note'])} Scanned {meta['n']} of 50 stocks.</p>
<div class="stats"><div><b class="pos">{meta['up']}</b>in uptrend</div><div><b class="neg">{meta['down']}</b>in downtrend</div>
<div><b>{len(trend_rows)}</b>at 20/55-day highs</div><div><b>{len(ctx_rows)}</b>pulled back</div></div>
{table(trend_rows, "At new 20 or 55-day highs (trend markers)",
       "#14 " + evline("donchian20") + ". #21 " + evline("turtle55") +
       ". The breakout gains in the backtest came from the market rising, not from the breakout itself.")}
{table(ctx_rows, "Short-term pullbacks (context only)",
       "#16 " + evline("rsi2") + ". #17 " + evline("streak_l") +
       ". A small bounce shows up before costs, but 0.34% delivery costs mostly remove it.")}
<h2>Removed after the backtest</h2>
<p class="muted">#31 Turtle Soup, #12 NR7, #07 inside day, #11 Bollinger squeeze and all intraday shorts
(streak fade, Turtle Soup) lost money after costs on Nifty 50 stocks, so the scanner no longer looks for them.
Details: <code>reports/backtest.html</code>.</p>
<h2>How to read this</h2>
<ul>
<li><b class="tag trend">blue tags</b> are trend markers. <b class="tag context">grey tags</b> are context. Hover a tag for its latest backtest numbers.</li>
<li>Trend: close above its 50-day average and the 50-day above the 200-day = uptrend; the reverse = downtrend.</li>
<li>Costs: about 0.08% per intraday round trip and 0.24% per delivery round trip on Nifty 50 stocks, before slippage.</li>
</ul>
<p class="disc">Educational tool. Not investment advice or a recommendation to buy or sell any security.
Prices come from Yahoo Finance and can be delayed or wrong; check them on your broker's terminal.</p>"""

    css = """body{background:#0b0b0b;color:#cfcfcf;font:14px 'Segoe UI',Helvetica,Arial,sans-serif;margin:0;padding:32px 40px}
h1{color:#fff;font-size:32px;margin:4px 0 10px}h2{color:#fff;font-size:19px;margin:34px 0 4px}
.kicker{font:11px Consolas,monospace;letter-spacing:3px;color:#888}b{color:#eee}.muted{color:#808080;font-size:12px}
.warn{border:1px solid #5a4318;background:#1f170b;color:#e8c27a;border-radius:8px;padding:10px 14px;margin:12px 0;max-width:900px}
.warn b{color:#ffd58a}
.stats{display:flex;gap:12px;margin:18px 0}.stats div{border:1px solid #2a2a2a;border-radius:8px;padding:10px 16px;font-size:12px;color:#999;min-width:120px}
.stats b{display:block;font:700 24px Consolas,monospace}
table{border-collapse:collapse;width:100%;margin-top:8px;font-size:12.5px}th{text-align:left;color:#888;font-weight:600;border-bottom:1px solid #333;padding:6px}
td{border-top:1px solid #1f1f1f;padding:7px 6px;vertical-align:top}td.n{text-align:right;font-family:Consolas,monospace;white-space:nowrap}
td.sym{color:#fff;font-weight:700}.pos{color:#3ecf8e}.neg{color:#e5484d}
.tag{display:inline-block;font:700 10px Consolas,monospace;padding:3px 6px;border-radius:4px;border:1px solid;margin:0 4px 4px 0;white-space:nowrap;cursor:help}
.tag.trend{color:#8fb0e0;border-color:#2b4366;background:#0e1622}.tag.context{color:#aaa;border-color:#3a3a3a;background:#151515}
ul{padding-left:18px;line-height:1.7}code{color:#ddd}.disc{color:#666;font-size:11px;margin-top:30px;max-width:900px}"""
    path.write_text(f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>Nifty 50 scan {e(meta["when"])}</title>'
                    f'<style>{css}</style></head><body>{body}</body></html>', encoding="utf-8")


def main() -> None:
    now = dt.datetime.now(IST)
    market_open = now.weekday() < 5 and dt.time(9, 15) <= now.time() < dt.time(15, 30)
    print("Fetching Nifty 50 list from NSE...")
    cons = get_constituents()
    ind = dict(zip(cons.Symbol, cons.Industry))
    print(f"Downloading 2 years of daily prices for {len(cons)} stocks...")
    data = download(list(cons.Symbol))
    missing = sorted(set(cons.Symbol) - set(data))
    ev = load_evidence()
    rows = []
    for sym, d in data.items():
        try:
            r = analyse(sym, d, now.date(), market_open)
            r["industry"] = ind.get(sym, "")
            rows.append(r)
        except Exception as exc:
            print(f"  {sym}: skipped ({exc})", file=sys.stderr)
    order = {"Uptrend": 0, "Mixed": 1, "Downtrend": 2}
    rows.sort(key=lambda r: (order[r["trend"]], -len(r["signals"]), -r["pct_200"]))

    bar_date = max(r["bar_date"] for r in rows)
    live_note = (f"Market open: the Live and Today columns use prices as of {now:%H:%M} IST."
                 if market_open else "Market closed: no live prices.")
    REPORTS.mkdir(exist_ok=True)
    stem = REPORTS / f"scan_{now:%Y-%m-%d}"
    meta = dict(when=f"{now:%d %b %Y, %H:%M} IST", bar_date=bar_date, live_note=live_note, n=len(rows),
                up=sum(r["trend"] == "Uptrend" for r in rows), down=sum(r["trend"] == "Downtrend" for r in rows))
    write_html(rows, meta, ev, stem.with_suffix(".html"))
    pd.DataFrame([{**r, "signals": "; ".join(f"{SETUPS[s][0]} {SETUPS[s][1]}" for s in r["signals"])}
                  for r in rows]).to_csv(stem.with_suffix(".csv"), index=False)

    print(f"\nBased on bar {bar_date}. {live_note}")
    if not ev:
        print("No backtest results found (run backtest.py) - tags will say 'not backtested yet'.")
    if missing:
        print(f"No data for: {', '.join(missing)}")
    print("Reminder: no setup passed the Nifty 50 backtest; this is a description, not trade signals.")
    print(f"\n{'STOCK':<12}{'TREND':<11}{'GROUP':<9}MATCHED")
    for r in rows:
        if r["signals"]:
            print(f"{r['symbol']:<12}{r['trend']:<11}{r['group']:<9}{', '.join(SETUPS[s][0] for s in r['signals'])}  {r['status']}")
    print(f"\nReport: {stem.with_suffix('.html')}")


if __name__ == "__main__":
    main()
