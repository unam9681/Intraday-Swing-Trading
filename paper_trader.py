"""PAPER trading of the 5-stock intraday plan on Nifty 50 stocks. It places NO real orders.

Rules are the ones simulated in intraday_feasibility.py (the least-bad variant, "gap+15m" with 10/10 points):
  Capital Rs 50,000 x5 intraday leverage -> Rs 50,000 exposure per stock, 5 stocks.
  9:30  pick the 5 stocks with the biggest move from yesterday's last price to the 9:30 price.
        Opening range = high/low of 9:15-9:30.
  After 9:30, buy on a break of the range high, short on a break of the low (first break wins),
        no new entries after 14:30. One trade per stock.
  Exit at +10 points (target) or -10 points (stop); anything open is closed at the 15:15 bar.
  Fills: level +/- 0.03% slippage; if one bar touches both target and stop, the stop is assumed.
  Costs: full NSE intraday charges (same costs() function as the backtest).

Usage
  python paper_trader.py                 live paper session for today (start any time before 15:15)
  python paper_trader.py --replay 2026-12-17   replay a past day from data/intraday_5m.pkl (test)

Outputs
  reports/paper_dashboard.html   refreshes itself every 30 s while the session runs
  data/paper/YYYY-MM-DD.json     the day's picks and trades
  data/paper/ledger.csv          one row per closed paper trade (the running track record)
Prices come from Yahoo Finance 1-minute bars, which can lag the exchange by a minute or more.
Educational tool, not investment advice.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import pathlib
import pickle
import sys
import time

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))

import pandas as pd  # noqa: E402
import yfinance as yf  # noqa: E402

from intraday_feasibility import SLIP, costs  # noqa: E402  (same costs and slippage as the backtest)
from publish import publish  # noqa: E402  (pushes dashboards to GitHub Pages; never raises)

CAPITAL, LEVERAGE, N_STOCKS = 50_000, 5, 5
PER_STOCK = CAPITAL * LEVERAGE / N_STOCKS
TARGET_PTS, STOP_PTS = 10, 10
OR_END, LAST_ENTRY, SQUARE_OFF, SESSION_END = dt.time(9, 30), dt.time(14, 30), dt.time(15, 15), dt.time(15, 20)
POLL_SECONDS = 60
# Backtest of these exact rules, 23 Sep - 17 Dec 2026 (58 days): -Rs 6,669 total, -Rs 115 a day, 41% winning days.
BACKTEST = dict(days=58, total=-6669, per_day=-115, win_days=41)

PAPER = HERE / "data" / "paper"
LEDGER = PAPER / "ledger.csv"
DASH = HERE / "reports" / "paper_dashboard.html"


def now_ist() -> pd.Timestamp:
    return pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)


# ----------------------------------------------------------------------------------------- engine
class Slot:
    """One picked stock. Fed bars in time order; mirrors simulate_trade() in the backtest."""

    def __init__(self, sym: str, move: float, orh: float, orl: float):
        self.sym, self.move, self.orh, self.orl = sym, move, orh, orl
        self.state = "waiting"  # waiting -> open -> closed, or 'no trade'
        self.side = self.qty = 0
        self.entry = self.exit = self.tp = self.sl = None
        self.entry_t = self.exit_t = None
        self.why = ""
        self.last = None

    def on_bar(self, t: pd.Timestamp, o: float, h: float, l: float, c: float):
        self.last = c
        if self.state == "waiting":
            if t.time() > LAST_ENTRY:
                self.state, self.why = "no trade", "no breakout by 14:30"
                return
            up, dn = h > self.orh, l < self.orl
            if up or dn:
                side = 1 if (up and not dn) or (up and dn and o >= (self.orh + self.orl) / 2) else -1
                lvl = self.orh if side == 1 else self.orl
                self.side, self.entry, self.entry_t = side, lvl * (1 + SLIP * side), t
                self.qty = int(PER_STOCK // self.entry)
                self.tp, self.sl = self.entry + side * TARGET_PTS, self.entry - side * STOP_PTS
                self.state = "open" if self.qty >= 1 else "no trade"
            return  # the entry bar itself is not checked for exits (same as the backtest)
        if self.state == "open":
            hit_sl = l <= self.sl if self.side == 1 else h >= self.sl
            hit_tp = h >= self.tp if self.side == 1 else l <= self.tp
            if hit_sl:
                self._close(t, self.sl, "stop")
            elif hit_tp:
                self._close(t, self.tp, "target")
            elif t.time() >= SQUARE_OFF:
                self._close(t, c, "3:15 exit")

    def force_close(self, t):
        if self.state == "open" and self.last is not None:
            self._close(t, self.last, "3:15 exit")
        elif self.state == "waiting":
            self.state, self.why = "no trade", "no breakout"

    def _close(self, t, level, why):
        self.exit, self.exit_t, self.why, self.state = level * (1 - SLIP * self.side), t, why, "closed"

    # money
    def _values(self, px):
        e = self.entry * self.qty
        x = px * self.qty
        return (e, x) if self.side == 1 else (x, e)

    def pnl(self) -> dict:
        if self.state not in ("open", "closed"):
            return dict(points=0.0, gross=0.0, cost=0.0, net=0.0)
        px = self.exit if self.state == "closed" else self.last * (1 - SLIP * self.side)
        gross = self.side * (px - self.entry) * self.qty
        c = costs(*self._values(px))
        return dict(points=self.side * (px - self.entry), gross=gross, cost=c, net=gross - c)

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in ("sym", "move", "orh", "orl", "state", "side", "qty", "entry",
                                            "tp", "sl", "exit", "why", "last")}
        d["entry_t"] = str(self.entry_t.time())[:5] if self.entry_t is not None else ""
        d["exit_t"] = str(self.exit_t.time())[:5] if self.exit_t is not None else ""
        return {**d, **self.pnl()}


def pick(today: dict[str, pd.DataFrame], prev_close: dict[str, float]) -> list[Slot]:
    """today: bars of the current day per symbol. Uses only bars before 9:30."""
    cands = []
    for s, g in today.items():
        first = g[g.index.time < OR_END]
        if len(first) < 3 or s not in prev_close:
            continue
        move = first.Close.iloc[-1] / prev_close[s] - 1
        cands.append((abs(move), Slot(s, move, first.High.max(), first.Low.min())))
    return [slot for _, slot in sorted(cands, key=lambda x: -x[0])[:N_STOCKS]]


def run_bars(slots: list[Slot], today: dict[str, pd.DataFrame], upto: pd.Timestamp | None):
    """Feed every completed bar from 9:30 (bar start < upto) to each slot. Stateless: rebuilt each poll."""
    for s in slots:
        g = today.get(s.sym)
        if g is None:
            continue
        g = g[g.index.time >= OR_END]
        if upto is not None:
            g = g[g.index < upto]
        for t, b in g.iterrows():
            s.on_bar(t, b.Open, b.High, b.Low, b.Close)
            if s.state in ("closed", "no trade"):
                break


# --------------------------------------------------------------------------------------- data
def yf_1m(symbols: list[str], period: str) -> dict[str, pd.DataFrame]:
    raw = yf.download([s + ".NS" for s in symbols], period=period, interval="1m", auto_adjust=False,
                      group_by="ticker", progress=False, threads=True)
    out = {}
    for s in symbols:
        try:
            d = raw[s + ".NS"].dropna(subset=["Open", "High", "Low", "Close"])
        except KeyError:
            continue
        if d.index.tz is not None:
            d.index = d.index.tz_convert("Asia/Kolkata").tz_localize(None)
        if len(d):
            out[s] = d
    return out


def split_days(data: dict[str, pd.DataFrame], day: dt.date):
    today, prev_close = {}, {}
    for s, d in data.items():
        dates = sorted(set(d.index.date))
        g = d[d.index.date == day]
        if len(g):
            today[s] = g
        before = [x for x in dates if x < day]
        if before:
            prev_close[s] = d[d.index.date == before[-1]].Close.iloc[-1]
    return today, prev_close


# ---------------------------------------------------------------------------------- records
def load_ledger() -> pd.DataFrame:
    if LEDGER.exists():
        return pd.read_csv(LEDGER, parse_dates=["day"])
    return pd.DataFrame(columns=["day", "sym", "side", "qty", "entry", "exit", "why", "points", "gross", "cost", "net"])


def save_day(day: dt.date, slots: list[Slot], status: str, replay: bool):
    PAPER.mkdir(parents=True, exist_ok=True)
    name = f"replay_{day}.json" if replay else f"{day}.json"
    (PAPER / name).write_text(json.dumps(dict(day=str(day), status=status, updated=str(now_ist())[:19],
                                              slots=[s.to_dict() for s in slots]), indent=1, default=float))


def append_ledger(day: dt.date, slots: list[Slot]):
    led = load_ledger()
    led = led[led.day.dt.date != day] if len(led) else led  # re-running a day replaces it
    rows = [dict(day=pd.Timestamp(day), sym=s.sym, side="BUY" if s.side == 1 else "SHORT", qty=s.qty,
                 entry=round(s.entry, 2), exit=round(s.exit, 2), why=s.why,
                 **{k: round(v, 2) for k, v in s.pnl().items()}) for s in slots if s.state == "closed"]
    led = pd.concat([led, pd.DataFrame(rows)], ignore_index=True) if rows else led
    if not rows:  # record a flat day so the day count stays honest
        led = pd.concat([led, pd.DataFrame([dict(day=pd.Timestamp(day), sym="-", side="-", qty=0, entry=0, exit=0,
                                                 why="no trades", points=0, gross=0, cost=0, net=0)])], ignore_index=True)
    PAPER.mkdir(parents=True, exist_ok=True)
    led.sort_values("day").to_csv(LEDGER, index=False)


# -------------------------------------------------------------------------------- dashboard
def rs(x: float, sign: bool = True) -> str:
    s = f"{abs(x):,.0f}"
    if not sign:
        return f"&#8377;{s}"
    return f"{'&minus;' if x < -0.5 else '+' if x > 0.5 else ''}&#8377;{s}"


def cls(x: float) -> str:
    return "pos" if x > 0.5 else "neg" if x < -0.5 else ""


def equity_svg(daily: pd.Series) -> str:
    """Single-series line of the paper account at each day's close. Hover a dot for the day."""
    if len(daily) < 1:
        return '<p class="muted">The equity line appears after the first finished paper day.</p>'
    eq = CAPITAL + daily.cumsum()
    pts = [(None, CAPITAL)] + list(eq.items())
    W, H, P = 720, 200, 36
    lo, hi = min(v for _, v in pts), max(v for _, v in pts)
    pad = max((hi - lo) * 0.15, 500)
    lo, hi = lo - pad, hi + pad
    X = lambda i: P + i * (W - 2 * P) / max(len(pts) - 1, 1)
    Y = lambda v: H - P + (v - lo) * -(H - 2 * P) / (hi - lo)
    line = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, (_, v) in enumerate(pts))
    dots = "".join(
        f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="4" class="dot"><title>{"Start" if d is None else d.strftime("%d %b")}: '
        f'&#8377;{v:,.0f}</title></circle><circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="12" fill="transparent">'
        f'<title>{"Start" if d is None else d.strftime("%d %b")}: &#8377;{v:,.0f}</title></circle>'
        for i, (d, v) in enumerate(pts))
    base = Y(CAPITAL)
    return (f'<svg viewBox="0 0 {W} {H}" class="eq" role="img" aria-label="Paper account value by day">'
            f'<line x1="{P}" x2="{W - P}" y1="{base:.1f}" y2="{base:.1f}" class="base"/>'
            f'<text x="{P}" y="{base - 6:.1f}" class="axis">start &#8377;{CAPITAL:,}</text>'
            f'<polyline points="{line}" class="ln"/>{dots}'
            f'<text x="{W - P}" y="{Y(pts[-1][1]) - 10:.1f}" class="axis" text-anchor="end">&#8377;{pts[-1][1]:,.0f}</text></svg>')


def write_dashboard(day: dt.date, slots: list[Slot], status: str, live: bool, replay: bool, out: pathlib.Path = DASH):
    led = load_ledger()
    hist = led[led.day.dt.date != day] if len(led) else led
    daily = hist.groupby(hist.day.dt.date).net.sum() if len(hist) else pd.Series(dtype=float)
    if replay:
        daily = pd.Series(dtype=float)
    today_net = sum(s.pnl()["net"] for s in slots)
    today_cost = sum(s.pnl()["cost"] for s in slots)
    realised = sum(s.pnl()["net"] for s in slots if s.state == "closed")
    trades = sum(s.state in ("open", "closed") for s in slots)
    finished_today = not replay and len(led) and (led.day.dt.date == day).any()
    if finished_today:  # today's session is over and in the ledger: count it as a finished day
        daily = pd.concat([daily, pd.Series({day: today_net})])
    equity = CAPITAL + daily.sum() + (0 if finished_today else today_net)
    ndays = len(daily)

    rows = ""
    for s in slots:
        p = s.pnl()
        side = {1: "BUY", -1: "SHORT"}.get(s.side, "&ndash;")
        d = s.to_dict()
        state = {"waiting": "Waiting for a break of the range", "open": f"Open since {d['entry_t']}",
                 "closed": f"Closed {d['exit_t']} &middot; {s.why}", "no trade": s.why}[s.state]
        f2 = lambda v: "&ndash;" if v is None else f"{v:,.2f}"
        rows += (f"<tr><td><b>{s.sym}</b></td><td class='num {cls(s.move)}'>{s.move * 100:+.2f}%</td>"
                 f"<td class='num'>{s.orh:,.2f} / {s.orl:,.2f}</td><td>{side}</td><td class='num'>{s.qty or '&ndash;'}</td>"
                 f"<td class='num'>{f2(s.entry)}</td><td class='num'>{f2(s.tp)} / {f2(s.sl)}</td>"
                 f"<td class='num'>{f2(s.exit if s.state == 'closed' else s.last)}</td>"
                 f"<td class='num {cls(p['points'])}'>{p['points']:+.2f}</td><td class='num'>{rs(p['cost'], False)}</td>"
                 f"<td class='num {cls(p['net'])}'><b>{rs(p['net'])}</b></td><td>{state}</td></tr>")
    if not slots:
        rows = "<tr><td colspan='12' class='muted'>No stocks picked yet. Picks are made at 9:30.</td></tr>"

    hist_rows = ""
    if len(daily):
        g = (led if finished_today else hist).groupby((led if finished_today else hist).day.dt.date)
        for d, grp in list(g)[::-1][:30]:
            real = grp[grp.sym != "-"]
            hist_rows += (f"<tr><td>{d:%a %d %b}</td><td class='num'>{len(real)}</td>"
                          f"<td class='num'>{(real.why == 'target').sum()}</td><td class='num'>{(real.why == 'stop').sum()}</td>"
                          f"<td class='num'>{rs(real.cost.sum(), False)}</td><td class='num {cls(grp.net.sum())}'><b>{rs(grp.net.sum())}</b></td></tr>")
    else:
        hist_rows = "<tr><td colspan='6' class='muted'>No finished paper days yet.</td></tr>"

    win_days = (daily > 0).mean() * 100 if ndays else 0
    per_day = daily.mean() if ndays else 0
    verdict = ("Too early to judge: at least 40 paper days are needed before the result means much."
               if ndays < 40 else
               "Still losing on paper. Do not connect a real account." if daily.sum() <= 0 else
               "Positive on paper so far. Compare with the backtest before considering anything real.")
    refresh = '<meta http-equiv="refresh" content="30">' if live else ""
    title = f"Replay of {day:%d %b %Y}" if replay else f"{day:%A %d %b %Y}"

    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">{refresh}
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Paper trading &middot; Nifty 50 intraday</title>
<style>
:root{{--bg:#f7f7f5;--card:#fff;--ink:#1d1d1b;--muted:#6b6b66;--line:#e4e4df;--pos:#1a7f4b;--neg:#b3261e;--acc:#2f5bd3;--warn:#fff4d6;--warnb:#e0b54a}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151514;--card:#1f1f1d;--ink:#ecece8;--muted:#a3a39c;--line:#34342f;--pos:#4cc38a;--neg:#ff7b72;--acc:#8ab4ff;--warn:#3a2f12;--warnb:#9c7a22}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:1180px;margin:0 auto;padding:20px}}h1{{font-size:22px;margin:0}}h2{{font-size:16px;margin:0 0 10px}}
.banner{{background:var(--warn);border:1px solid var(--warnb);border-radius:8px;padding:10px 14px;margin:12px 0 16px}}
.sub{{color:var(--muted);margin-top:4px}}.muted{{color:var(--muted)}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:16px}}
.tile,.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}}
.tile .k{{color:var(--muted);font-size:12px}}.tile .v{{font-size:24px;font-weight:650;margin-top:2px;font-variant-numeric:tabular-nums}}
.card{{margin-bottom:16px;overflow-x:auto}}table{{border-collapse:collapse;width:100%}}
th,td{{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);white-space:nowrap}}th{{font-size:12px;color:var(--muted);font-weight:600}}
.num{{text-align:right;font-variant-numeric:tabular-nums}}.pos{{color:var(--pos)}}.neg{{color:var(--neg)}}
.grid2{{display:grid;grid-template-columns:3fr 2fr;gap:16px}}@media (max-width:860px){{.grid2{{grid-template-columns:1fr}}}}
.eq{{width:100%;height:auto}}.eq .ln{{fill:none;stroke:var(--acc);stroke-width:2}}.eq .dot{{fill:var(--acc);stroke:var(--card);stroke-width:2}}
.eq .base{{stroke:var(--line);stroke-dasharray:4 4}}.eq .axis{{fill:var(--muted);font-size:13px}}
ul{{margin:6px 0 0;padding-left:18px}}li{{margin:3px 0}}
</style></head><body><main>
<div class="muted"><b>Intraday paper</b> &middot; <a href="swing_dashboard.html" style="color:var(--acc)">Swing paper</a></div>
<h1>Paper trading &middot; Nifty 50 intraday, 5 stocks</h1>
<div class="sub">{title} &middot; <b>{html.escape(status)}</b> &middot; updated {now_ist():%H:%M:%S} IST{' &middot; refreshes every 30 s' if live else ''}</div>
<div class="banner"><b>Paper only: no real orders are sent.</b> Trades are simulated on Yahoo Finance 1-minute prices, which can lag the exchange by a minute or more.
The same rules lost money in the 58-day backtest ({rs(BACKTEST['total'])} on &#8377;50,000). This page is here to check that on new days, not to make money. Educational, not investment advice.</div>
<div class="tiles">
<div class="tile"><div class="k">Paper account</div><div class="v {cls(equity - CAPITAL)}">{rs(equity, False)}</div><div class="muted">started at &#8377;{CAPITAL:,}</div></div>
<div class="tile"><div class="k">Today, after costs</div><div class="v {cls(today_net)}">{rs(today_net)}</div><div class="muted">realised {rs(realised)}</div></div>
<div class="tile"><div class="k">Trades today</div><div class="v">{trades} / {N_STOCKS}</div><div class="muted">costs {rs(today_cost, False)}</div></div>
<div class="tile"><div class="k">Paper days so far</div><div class="v">{ndays}</div><div class="muted">{f'{win_days:.0f}% winning &middot; {rs(per_day)}/day' if ndays else 'none finished yet'}</div></div>
</div>
<div class="card"><h2>Today's 5 picks</h2><table>
<tr><th>Stock</th><th class="num">Move at 9:30</th><th class="num">Range high / low</th><th>Side</th><th class="num">Qty</th><th class="num">Entry</th>
<th class="num">Target / stop</th><th class="num">Last / exit</th><th class="num">Points</th><th class="num">Costs</th><th class="num">P&amp;L after costs</th><th>Status</th></tr>
{rows}</table></div>
<div class="grid2">
<div class="card"><h2>Paper account by day</h2>{equity_svg(daily)}
<p class="muted">Backtest of these rules: {rs(BACKTEST['per_day'])}/day on average, {BACKTEST['win_days']}% winning days over {BACKTEST['days']} days.</p>
<p><b>{verdict}</b></p></div>
<div class="card"><h2>Rules being tested</h2><ul>
<li>&#8377;50,000 at 5&times; intraday leverage: &#8377;50,000 exposure in each of 5 stocks.</li>
<li>9:30: pick the 5 Nifty 50 stocks that moved most from yesterday's close.</li>
<li>Buy if the price breaks the 9:15&ndash;9:30 high, short if it breaks the low. No new trades after 14:30.</li>
<li>Exit at +{TARGET_PTS} points or &minus;{STOP_PTS} points; anything open closes at 15:15.</li>
<li>0.03% slippage on each fill and full NSE intraday charges.</li></ul>
<p class="muted">Before any real money: 40+ paper days that beat costs, then your broker's API with your own keys, entered by you.</p></div>
</div>
<div class="card"><h2>Past paper days</h2><table><tr><th>Day</th><th class="num">Trades</th><th class="num">Targets</th><th class="num">Stops</th><th class="num">Costs</th><th class="num">Net</th></tr>
{hist_rows}</table></div>
</main></body></html>"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")


# ------------------------------------------------------------------------------------ sessions
def replay(day: dt.date):
    data = pickle.load(open(HERE / "data" / "intraday_5m.pkl", "rb"))
    today, prev_close = split_days(data, day)
    if not today:
        sys.exit(f"No 5-minute data for {day} in data/intraday_5m.pkl")
    slots = pick(today, prev_close)
    run_bars(slots, today, None)
    for s in slots:
        s.force_close(pd.Timestamp.combine(day, SQUARE_OFF))
    save_day(day, slots, "Replay finished", replay=True)
    out = HERE / "reports" / f"paper_replay_{day}.html"
    write_dashboard(day, slots, "Replay finished (5-minute bars)", live=False, replay=True, out=out)
    for s in slots:
        d = s.to_dict()
        print(f"{d['sym']:<11} {d['state']:<8} side {d['side']:+d} entry {d['entry'] or 0:>9.2f} exit {d['exit'] or 0:>9.2f} "
              f"{d['why']:<10} net {d['net']:>8.1f}")
    print(f"Day net: {sum(s.pnl()['net'] for s in slots):.1f}   dashboard: {out}")


def live():
    from nifty_scanner import get_constituents

    day = now_ist().date()
    if day.weekday() >= 5:
        write_dashboard(day, [], "Weekend: market closed", live=False, replay=False)
        return
    syms = list(get_constituents().Symbol)
    write_dashboard(day, [], "Waiting for 9:30", live=True, replay=False)
    if "--no-open" not in sys.argv:
        import os
        os.startfile(DASH)  # opens the dashboard in the default browser; it refreshes itself
    print("publish:", publish("intraday: waiting for 9:30", force=True))

    pick_at = pd.Timestamp.combine(day, OR_END) + pd.Timedelta(seconds=45)
    while now_ist() < pick_at:
        time.sleep(min(30, max(1, (pick_at - now_ist()).total_seconds())))

    saved = PAPER / f"{day}.json"
    data = yf_1m(syms, "5d")
    today, prev_close = split_days(data, day)
    if len(today) < 40:
        write_dashboard(day, [], "No trading today (holiday or no data)", live=False, replay=False)
        publish("intraday: no trading today", force=True)
        print("No intraday data for today; market holiday or data problem.")
        return
    if saved.exists():  # restarted mid-day: keep the original picks
        keep = [d["sym"] for d in json.loads(saved.read_text())["slots"]]
        slots = [s for s in pick(today, prev_close) if s.sym in keep] or pick(today, prev_close)
    else:
        slots = pick(today, prev_close)
    picked = [(s.sym, s.move, s.orh, s.orl) for s in slots]
    print(f"{now_ist():%H:%M} picks: " + ", ".join(f"{s} {m * 100:+.2f}%" for s, m, _, _ in picked))

    while True:
        t_now = now_ist()
        today_5, _ = split_days(yf_1m([p[0] for p in picked], "1d"), day) if t_now > pick_at + pd.Timedelta(seconds=5) else (today, None)
        for s in picked:
            if s[0] in today_5:
                today[s[0]] = today_5[s[0]]
        slots = [Slot(*p) for p in picked]
        done_minute = t_now.floor("min")  # bars that started before this minute are complete
        run_bars(slots, today, done_minute)
        finished = t_now.time() >= SESSION_END or all(s.state in ("closed", "no trade") for s in slots)
        if t_now.time() >= SESSION_END:
            for s in slots:
                s.force_close(t_now)
        status = "Session finished" if finished else f"Trading: {sum(s.state == 'open' for s in slots)} open"
        save_day(day, slots, status, replay=False)
        if finished:
            append_ledger(day, slots)
        write_dashboard(day, slots, status, live=not finished, replay=False)
        pub = publish(f"intraday: {status}", force=finished)
        print(f"{t_now:%H:%M:%S} {status}  today {sum(s.pnl()['net'] for s in slots):+.0f}  [{pub}]")
        if finished:
            return
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replay", help="replay a past day (YYYY-MM-DD) from data/intraday_5m.pkl")
    ap.add_argument("--no-open", action="store_true", help="do not open the dashboard")
    a = ap.parse_args()
    if a.replay:
        replay(dt.date.fromisoformat(a.replay))
    else:
        live()
