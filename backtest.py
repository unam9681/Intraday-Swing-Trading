"""Backtests the Setup Atlas shortlist on Nifty 50 stocks (daily bars).

Exact rules (signal on the close of day t, act at day t+1 or later; no look-ahead):

LONG (delivery, held overnight)
  #14 Donchian 20   close > highest high of prior 20 days. Exit: close < lowest low of prior 10 days.
  #21 Turtle 55     close > highest high of prior 55 days. Exit: close < lowest low of prior 20 days.
  #17 Streak fade   3+ consecutive lower closes. Exit: first higher close, or after 5 days.
  #31 Turtle Soup   low < prior 20-day low (that low 4+ days old), close back above it.
                    Stop: signal-day low. Exit: after 5 days.
  #16 RSI(2)        RSI(2) < 10 and close > 200-day average. Exit: close > 5-day average, or after 10 days.
  #12 NR7 / #07 Inside day / #11 Squeeze
                    Buy-stop at signal-day high on day t+1 only. Stop: signal-day low. Exit: after 5 days.
  Entries at the next open (or the buy-stop level); exits at the next open after the exit
  signal; stops fill at the stop or at the open if it gaps through.

SHORT (intraday only, as the cash market requires)
  #17 Streak fade   3+ consecutive higher closes -> short day t+1 open, cover day t+1 close.
  #31 Turtle Soup   mirror of the long rule -> short day t+1 open, cover day t+1 close.

ADR (#2, intraday both ways)
  Excess = ADR close-to-close return on US date t minus the Indian stock's return on Indian date t.
  Excess > +1%: buy at the next Indian open, sell at that close. Excess < -1%: short the same way.

Costs per round trip (NSE cash, discount broker, plus 0.05% slippage per side):
  delivery 0.24% + 0.10% = 0.34%;  intraday 0.08% + 0.10% = 0.18%.

Benchmark: for every trade, the equal-weight average return of all Nifty 50 stocks
(that have data) over the same entry->exit dates. 'Excess' = trade gross - benchmark.

Pass gates (all required): 100+ trades in each period, net profit factor > 1.10 in both
2010-2019 (in-sample) and 2020-2026 (out-of-sample), and positive average excess in both.
"""
from __future__ import annotations

import html
import pathlib
import pickle

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
COST_DELIVERY = 0.0034
COST_INTRADAY = 0.0018
START = pd.Timestamp("2010-01-01")
SPLIT = pd.Timestamp("2020-01-01")

SETUPS = [  # id, atlas no, name, side, global verdict
    ("donchian20", "#14", "Donchian 20-day breakout", "long", "EARLY PASS"),
    ("turtle55", "#21", "Turtle 55-day breakout", "long", "EARLY PASS"),
    ("streak_l", "#17", "Daily streak fade (long)", "long", "SURVIVED"),
    ("streak_s", "#17", "Daily streak fade (short, intraday)", "short", "SURVIVED"),
    ("soup_l", "#31", "Turtle Soup (long)", "long", "EARLY PASS"),
    ("soup_s", "#31", "Turtle Soup (short, intraday)", "short", "EARLY PASS"),
    ("adr", "#02", "ADR overnight lead (intraday)", "both", "SURVIVED*"),
    ("rsi2", "#16", "RSI(2) snapback", "long", "KILLED"),
    ("nr7", "#12", "NR7 breakout", "long", "KILLED"),
    ("inside", "#07", "Inside day breakout", "long", "ON THE BENCH"),
    ("squeeze", "#11", "Bollinger squeeze breakout", "long", "KILLED"),
]


def rsi(close: pd.Series, n: int) -> np.ndarray:
    diff = close.diff()
    up = diff.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-diff.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).to_numpy()


def streaks(c: np.ndarray) -> np.ndarray:
    s = np.zeros(len(c), dtype=int)
    for i in range(1, len(c)):
        if c[i] > c[i - 1]:
            s[i] = s[i - 1] + 1 if s[i - 1] > 0 else 1
        elif c[i] < c[i - 1]:
            s[i] = s[i - 1] - 1 if s[i - 1] < 0 else -1
    return s


class Stock:
    def __init__(self, sym: str, d: pd.DataFrame):
        self.sym = sym
        self.dates = d.index
        self.O, self.H, self.L, self.C = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
        self.n = len(d)
        h, l, c = d.High, d.Low, d.Close
        self.hi20p = h.rolling(20).max().shift(1).to_numpy()
        self.lo20p = l.rolling(20).min().shift(1).to_numpy()
        self.lo10p = l.rolling(10).min().shift(1).to_numpy()
        self.hi55p = h.rolling(55).max().shift(1).to_numpy()
        self.sma5 = c.rolling(5).mean().to_numpy()
        self.sma200 = c.rolling(200).mean().to_numpy()
        self.rsi2 = rsi(c, 2)
        self.streak = streaks(self.C)
        rng = (h - l)
        self.nr7 = (rng <= rng.rolling(7).min()).to_numpy()
        self.inside = ((h < h.shift(1)) & (l > l.shift(1))).to_numpy()
        bbw = 4 * c.rolling(20).std() / c.rolling(20).mean()
        self.squeeze = (bbw <= bbw.rolling(120).min() * 1.02).to_numpy()
        # age (in bars) of the prior 20-day low / high
        lo_pos = l.rolling(20).apply(np.argmin, raw=True).shift(1).to_numpy()
        hi_pos = h.rolling(20).apply(np.argmax, raw=True).shift(1).to_numpy()
        self.lo_age = 20 - lo_pos
        self.hi_age = 20 - hi_pos
        # bad-data guard: daily moves beyond 35% are treated as data errors
        ret = np.abs(np.diff(self.C, prepend=self.C[0]) / np.r_[self.C[0], self.C[:-1]])
        self.bad = ret > 0.35
        self.valid_from = int(np.searchsorted(self.dates, START))
        self.valid_from = max(self.valid_from, 200)


def run_long(s: Stock, sig, exit_fn=None, stop=None, max_days=None, entry_level=None):
    trades, i = [], s.valid_from
    while i < s.n - 2:
        if not sig[i]:
            i += 1
            continue
        e = i + 1
        if entry_level is not None:
            lvl = entry_level[i]
            if s.H[e] < lvl:
                i += 1
                continue
            px = max(s.O[e], lvl)
        else:
            px = s.O[e]
        stp = stop[i] if stop is not None else None
        j = e
        while True:
            if stp is not None and s.L[j] <= stp:
                xpx = stp if (j == e and entry_level is not None) else min(s.O[j], stp)
                x = j
                break
            held = j - e + 1
            if (exit_fn is not None and exit_fn(j)) or (max_days and held >= max_days) or j + 1 >= s.n:
                x = min(j + 1, s.n - 1)
                xpx = s.O[x] if j + 1 < s.n else s.C[j]
                break
            j += 1
        if not s.bad[e:x + 1].any():
            trades.append((s.sym, s.dates[e], s.dates[x], 1, px, xpx, x - e, False))
        i = x
    return trades


def run_intraday(s: Stock, sig, side: int):
    out = []
    for i in range(s.valid_from, s.n - 1):
        if sig[i] and not s.bad[i + 1]:
            out.append((s.sym, s.dates[i + 1], s.dates[i + 1], side, s.O[i + 1], s.C[i + 1], 0, True))
    return out


def stock_trades(s: Stock) -> dict[str, list]:
    with np.errstate(invalid="ignore"):
        T = {}
        T["donchian20"] = run_long(s, s.C > s.hi20p, exit_fn=lambda j: s.C[j] < s.lo10p[j])
        T["turtle55"] = run_long(s, s.C > s.hi55p, exit_fn=lambda j: s.C[j] < s.lo20p[j])
        T["streak_l"] = run_long(s, s.streak <= -3, exit_fn=lambda j: s.C[j] > s.C[j - 1], max_days=5)
        T["streak_s"] = run_intraday(s, s.streak >= 3, -1)
        soup_l = (s.L < s.lo20p) & (s.C > s.lo20p) & (s.lo_age >= 4)
        soup_s = (s.H > s.hi20p) & (s.C < s.hi20p) & (s.hi_age >= 4)
        T["soup_l"] = run_long(s, soup_l, stop=s.L, max_days=5)
        T["soup_s"] = run_intraday(s, soup_s, -1)
        T["rsi2"] = run_long(s, (s.rsi2 < 10) & (s.C > s.sma200), exit_fn=lambda j: s.C[j] > s.sma5[j], max_days=10)
        for k, sig in (("nr7", s.nr7), ("inside", s.inside), ("squeeze", s.squeeze)):
            T[k] = run_long(s, sig, stop=s.L, max_days=5, entry_level=s.H)
    return T


def adr_trades(stocks: dict, adrs: dict, adr_map: dict) -> list:
    out = []
    for sym, tk in adr_map.items():
        if sym not in stocks or tk not in adrs:
            continue
        d = stocks[sym]
        ind = pd.DataFrame({"O": d.Open, "C": d.Close})
        ind["r"] = ind.C.pct_change()
        a = adrs[tk].Close.pct_change().rename("ar")
        a.index = a.index.tz_localize(None) if a.index.tz is not None else a.index
        j = ind.join(a, how="left")
        j["ex"] = j.ar - j.r
        j["nO"], j["nC"], j["nd"] = j.O.shift(-1), j.C.shift(-1), j.index.to_series().shift(-1)
        j = j[(j.index >= START) & j.ex.notna() & j.nO.notna()]
        j = j[j.r.abs() < 0.35]
        for dt_, row in j.iterrows():
            if row.ex > 0.01:
                out.append((sym, row.nd, row.nd, 1, row.nO, row.nC, 0, True))
            elif row.ex < -0.01:
                out.append((sym, row.nd, row.nd, -1, row.nO, row.nC, 0, True))
    return out


def main():
    data = pickle.load(open(HERE / "data" / "history.pkl", "rb"))
    raw = data["stocks"]
    stocks = {k: Stock(k, v) for k, v in raw.items()}

    opens = pd.DataFrame({k: v.Open for k, v in raw.items()})
    closes = pd.DataFrame({k: v.Close for k, v in raw.items()})
    bench_intraday = (closes / opens - 1).mean(axis=1)

    rows = []
    for s in stocks.values():
        for k, tr in stock_trades(s).items():
            rows += [(k,) + t for t in tr]
    rows += [("adr",) + t for t in adr_trades(raw, data["adrs"], data["adr_map"])]
    T = pd.DataFrame(rows, columns=["setup", "symbol", "entry_date", "exit_date", "side",
                                    "entry", "exit", "bars", "intraday"])

    T["gross"] = T.side * (T.exit / T.entry - 1)
    T["net"] = T.gross - np.where(T.intraday, COST_INTRADAY, COST_DELIVERY)
    # benchmark: equal-weight universe over the same dates
    o_idx = {d: i for i, d in enumerate(opens.index)}
    O = opens.to_numpy()
    bench = []
    for e, x, intra in zip(T.entry_date, T.exit_date, T.intraday):
        if intra:
            bench.append(bench_intraday.get(e, np.nan))
        else:
            r = O[o_idx[x]] / O[o_idx[e]] - 1
            bench.append(np.nanmean(r))
    T["bench"] = np.array(bench) * T.side
    T["excess"] = T.gross - T.bench
    T["period"] = np.where(T.entry_date < SPLIT, "2010-19", "2020-26")
    T.to_csv(HERE / "reports" / "backtest_trades.csv", index=False)

    def stats(g: pd.DataFrame) -> dict:
        wins, losses = g.net[g.net > 0].sum(), -g.net[g.net < 0].sum()
        sd = g.excess.std()
        return dict(trades=len(g), win=(g.net > 0).mean() * 100, avg_net=g.net.mean() * 100,
                    pf=wins / losses if losses > 0 else np.nan, excess=g.excess.mean() * 100,
                    t=g.excess.mean() / sd * np.sqrt(len(g)) if sd > 0 else np.nan,
                    bars=g.bars.mean())

    res = []
    for sid, num, name, side, glob in SETUPS:
        g = T[T.setup == sid]
        a, b, all_ = stats(g[g.period == "2010-19"]), stats(g[g.period == "2020-26"]), stats(g)
        ok = all(p["trades"] >= 100 and p["pf"] > 1.10 and p["excess"] > 0 for p in (a, b))
        some = (a["pf"] > 1.0 and b["pf"] > 1.0) or (a["excess"] > 0 and b["excess"] > 0)
        verdict = "PASS" if ok else ("MIXED" if some else "FAIL")
        res.append(dict(id=sid, num=num, name=name, side=side, glob=glob, verdict=verdict, all=all_, is_=a, oos=b))

    # per-year net for passing/mixed setups
    T["year"] = T.entry_date.dt.year
    yearly = T.pivot_table(index="year", columns="setup", values="net", aggfunc="mean") * 100

    pickle.dump(dict(res=res, yearly=yearly), open(HERE / "data" / "backtest_results.pkl", "wb"))
    print(f"{'setup':<38}{'verdict':<8}{'period':<9}{'trades':>7}{'win%':>7}{'avgnet%':>9}{'PF':>6}{'excess%':>9}{'t':>6}{'bars':>6}")
    for r in res:
        for lab, p in (("2010-19", r["is_"]), ("2020-26", r["oos"])):
            print(f"{r['num'] + ' ' + r['name']:<38}{r['verdict']:<8}{lab:<9}{p['trades']:>7}{p['win']:>7.1f}"
                  f"{p['avg_net']:>9.3f}{p['pf']:>6.2f}{p['excess']:>9.3f}{p['t']:>6.1f}{p['bars']:>6.1f}")
    write_report(res, yearly, T)


def write_report(res, yearly, T):
    e = html.escape
    cls = {"PASS": "pass", "MIXED": "mixed", "FAIL": "fail"}

    def cell(p, k, f):
        v = p[k]
        if pd.isna(v):
            return "–"
        c = ""
        if k in ("avg_net", "excess"):
            c = "pos" if v > 0 else "neg"
        if k == "pf":
            c = "pos" if v > 1.1 else ("neg" if v < 1 else "")
        return f'<span class="{c}">{v:{f}}</span>'

    rows = ""
    for r in res:
        for i, (lab, p) in enumerate((("2010–19", r["is_"]), ("2020–26", r["oos"]))):
            first = i == 0
            rows += "<tr" + (' class="top"' if first else "") + ">"
            if first:
                rows += (f'<td rowspan="2" class="nm"><b>{e(r["num"])} {e(r["name"])}</b>'
                         f'<div class="muted">global: {e(r["glob"])}</div></td>'
                         f'<td rowspan="2"><span class="tag {cls[r["verdict"]]}">{r["verdict"]}</span></td>')
            rows += (f'<td class="muted">{lab}</td><td class="n">{p["trades"]:,}</td><td class="n">{cell(p,"win",".1f")}%</td>'
                     f'<td class="n">{cell(p,"avg_net","+.3f")}%</td><td class="n">{cell(p,"pf",".2f")}</td>'
                     f'<td class="n">{cell(p,"excess","+.3f")}%</td><td class="n">{cell(p,"t",".1f")}</td>'
                     f'<td class="n">{p["bars"]:.1f}</td></tr>')

    counts = {v: sum(r["verdict"] == v for r in res) for v in ("PASS", "MIXED", "FAIL")}
    yr = yearly[[r["id"] for r in res if r["id"] in yearly.columns]]
    yhead = "".join(f"<th>{e(next(x['num'] for x in res if x['id']==c))}<br><span class='muted'>{e(c)}</span></th>" for c in yr.columns)
    ybody = ""
    for y, row in yr.iterrows():
        ybody += f"<tr><td>{y}</td>" + "".join(
            "<td class='n'>–</td>" if pd.isna(v) else f"<td class='n {'pos' if v > 0 else 'neg'}'>{v:+.2f}</td>" for v in row) + "</tr>"

    css = """body{background:#0b0b0b;color:#cfcfcf;font:14px 'Segoe UI',Helvetica,Arial,sans-serif;margin:0;padding:32px 40px;max-width:1300px}
h1{color:#fff;font-size:32px;margin:4px 0 10px}h2{color:#fff;font-size:19px;margin:34px 0 6px}
.kicker{font:11px Consolas,monospace;letter-spacing:3px;color:#888}b{color:#eee}.muted{color:#808080;font-size:11.5px}
.stats{display:flex;gap:12px;margin:18px 0}.stats div{border:1px solid #2a2a2a;border-radius:8px;padding:10px 16px;font-size:12px;color:#999;min-width:120px}
.stats b{display:block;font:700 24px Consolas,monospace}
table{border-collapse:collapse;width:100%;margin-top:8px;font-size:12.5px}th{text-align:left;color:#888;font-weight:600;border-bottom:1px solid #333;padding:6px}
td{padding:6px;vertical-align:top}tr.top td{border-top:1px solid #262626}td.n{text-align:right;font-family:Consolas,monospace;white-space:nowrap}
.pos{color:#3ecf8e}.neg{color:#e5484d}
.tag{display:inline-block;font:700 10px Consolas,monospace;letter-spacing:1.5px;padding:4px 8px;border-radius:4px;border:1px solid}
.pass{color:#3ecf8e;border-color:#1f5a40;background:#0d1f17}.mixed{color:#e0a33a;border-color:#5a4318;background:#1f170b}.fail{color:#e5484d;border-color:#5a1f22;background:#1f0d0e}
ul{padding-left:18px;line-height:1.7;font-size:13px}code{color:#ddd}.yr td,.yr th{font-size:11.5px;padding:4px 6px;border-top:1px solid #1c1c1c}"""
    body = f"""<div class="kicker">SETUP ATLAS · NIFTY 50 STOCKS · DAILY BACKTEST</div>
<h1>Which setups survive Indian data?</h1>
<p>Current Nifty 50 stocks, daily bars, 2010 to Dec 2026. Every trade pays NSE costs plus slippage
(0.34% per delivery round trip, 0.18% intraday). Each trade is compared with holding all Nifty 50 stocks equally over the same days.</p>
<div class="stats"><div><b class="pos">{counts['PASS']}</b>pass all gates</div><div><b style="color:#e0a33a">{counts['MIXED']}</b>mixed</div>
<div><b class="neg">{counts['FAIL']}</b>fail</div><div><b>{len(T):,}</b>trades tested</div></div>
<h2>Results</h2>
<p class="muted">PASS = 100+ trades, net profit factor above 1.10 and positive excess return in <i>both</i> periods.
MIXED = profitable or beats the universe in both periods, but not all gates. Excess = average trade return minus the universe over the same dates (before costs).
t = t-statistic of excess; above about 2 is unlikely to be luck.</p>
<table><thead><tr><th>Setup</th><th>Verdict</th><th>Period</th><th>Trades</th><th>Win</th><th>Avg net</th><th>PF net</th><th>Excess</th><th>t</th><th>Days held</th></tr></thead>
<tbody>{rows}</tbody></table>
<h2>Average net return per trade, by year (%)</h2>
<table class="yr"><thead><tr><th>Year</th>{yhead}</tr></thead><tbody>{ybody}</tbody></table>
<h2>Limits of this test</h2>
<ul>
<li><b>Survivorship bias.</b> It uses <i>today's</i> 50 stocks for the whole history. Stocks that fell out of the index (often after falling) are missing, which flatters long setups. Point-in-time membership would fix this.</li>
<li><b>Daily bars only.</b> Stops and buy-stops assume fills at the level; same-day order of high and low is unknown. Intraday shorts assume an open entry and close exit with no intraday stop.</li>
<li><b>Prices from Yahoo Finance</b>, adjusted for splits and dividends. Days moving more than 35% are treated as bad data and skipped.</li>
<li><b>Not tested:</b> #19 square-off reversion (needs years of intraday data) and #40 index rebalancing (needs dated index changes).</li>
<li><b>Many setups were tested at once.</b> With 11 tests, one false pass at the 5% level is expected. Weight the out-of-sample column and t-stats more than any single number.</li>
<li>*The original #02 global setup was an Asia range breakout; the ADR lead is the India substitute, so its global verdict is only a loose reference.</li>
</ul>
<p class="muted">Educational research only, not investment advice. Past results do not guarantee future results. Trades: <code>reports/backtest_trades.csv</code>. Robustness checks (ADR thresholds, lenient same-day stops, longer streaks): <code>reports/robustness.txt</code>.</p>"""
    (HERE / "reports" / "backtest.html").write_text(
        f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>Nifty 50 setup backtest</title><style>{css}</style></head><body>{body}</body></html>',
        encoding="utf-8")
    print("Report:", HERE / "reports" / "backtest.html")


if __name__ == "__main__":
    main()
