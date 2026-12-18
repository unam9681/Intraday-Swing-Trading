"""Downloads the last ~60 days of 5-minute bars for all Nifty 50 stocks (Yahoo's limit)
into data/intraday_5m.pkl."""
import pathlib
import pickle

import yfinance as yf

from nifty_scanner import get_constituents

HERE = pathlib.Path(__file__).parent

if __name__ == "__main__":
    syms = list(get_constituents().Symbol)
    raw = yf.download([s + ".NS" for s in syms], period="60d", interval="5m", auto_adjust=False,
                      group_by="ticker", progress=False, threads=True)
    out = {}
    for s in syms:
        try:
            d = raw[s + ".NS"].dropna(subset=["Open", "High", "Low", "Close"])
        except KeyError:
            continue
        if d.index.tz is not None:
            d.index = d.index.tz_convert("Asia/Kolkata").tz_localize(None)
        if len(d):
            out[s] = d
    (HERE / "data").mkdir(exist_ok=True)
    pickle.dump(out, open(HERE / "data" / "intraday_5m.pkl", "wb"))
    any_ = next(iter(out.values()))
    days = sorted({t.date() for t in any_.index})
    print(f"{len(out)} stocks, {len(days)} days: {days[0]} -> {days[-1]}, bars/day ~{len(any_) // len(days)}")
