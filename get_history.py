"""Downloads daily history for the current Nifty 50 stocks and the US ADRs of
five of them, and caches it in data/history.pkl for the backtester."""
import pathlib
import pickle

import yfinance as yf

from nifty_scanner import get_constituents

HERE = pathlib.Path(__file__).parent
ADRS = {"INFY": "INFY", "WIPRO": "WIT", "HDFCBANK": "HDB", "ICICIBANK": "IBN", "DRREDDY": "RDY"}


def fetch(tickers):
    raw = yf.download(tickers, start="2009-01-01", interval="1d", auto_adjust=True,
                      group_by="ticker", progress=False, threads=True)
    out = {}
    for t in tickers:
        try:
            d = raw[t].dropna(subset=["Open", "High", "Low", "Close"])
        except KeyError:
            continue
        d = d[(d.Open > 0) & (d.High >= d.Low)]
        if len(d) > 250:
            out[t] = d
    return out


if __name__ == "__main__":
    cons = get_constituents()
    syms = list(cons.Symbol)
    stocks = {k[:-3]: v for k, v in fetch([s + ".NS" for s in syms]).items()}
    adrs = fetch(list(ADRS.values()))
    (HERE / "data").mkdir(exist_ok=True)
    with open(HERE / "data" / "history.pkl", "wb") as f:
        pickle.dump({"stocks": stocks, "adrs": adrs, "adr_map": ADRS,
                     "industry": dict(zip(cons.Symbol, cons.Industry))}, f)
    for s in syms:
        d = stocks.get(s)
        print(f"{s:<12}", "MISSING" if d is None else f"{d.index[0].date()} -> {d.index[-1].date()}  {len(d)} bars")
    print("ADRs:", {k: f"{v.index[0].date()}..{len(v)}" for k, v in adrs.items()})
