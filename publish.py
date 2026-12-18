"""Copies the two paper-trading dashboards into docs/ and pushes them to GitHub, so GitHub Pages
serves them to your phone. Never raises: a failed push must not stop a trading session.
Pushes at most once every MIN_GAP seconds unless force=True."""
from __future__ import annotations

import datetime as dt
import os
import pathlib
import shutil
import subprocess
import time

HERE = pathlib.Path(__file__).parent
DOCS = HERE / "docs"
STAMP = HERE / "data" / ".last_push"
MIN_GAP = 300
FILES = ("paper_dashboard.html", "swing_dashboard.html")

INDEX = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="60"><title>Nifty 50 paper trading</title>
<style>body{{margin:0;font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;background:#f7f7f5;color:#1d1d1b}}
@media (prefers-color-scheme:dark){{body{{background:#151514;color:#ecece8}}a.b{{background:#1f1f1d;border-color:#34342f}}}}
main{{max-width:520px;margin:0 auto;padding:24px 18px}}h1{{font-size:22px;margin:0 0 4px}}p{{color:#888;margin:0 0 20px}}
a.b{{display:block;padding:18px;margin:0 0 12px;border:1px solid #e4e4df;border-radius:12px;background:#fff;color:inherit;text-decoration:none}}
a.b b{{display:block;font-size:18px}}small{{color:#888}}</style></head><body><main>
<h1>Nifty 50 paper trading</h1><p>Simulated trades only, no real orders. Updated {when} IST.</p>
<a class="b" href="paper_dashboard.html"><b>Intraday paper &rarr;</b><small>5 stocks, &#8377;50k at 5&times;, 9:30&ndash;15:15, updates every 5 min</small></a>
<a class="b" href="swing_dashboard.html"><b>Swing paper &rarr;</b><small>10 momentum stocks, &#8377;50k, monthly rebalance, updates after 4 pm</small></a>
<p>Educational testing, not investment advice.</p></main></body></html>"""


def _git(*args, timeout=120):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="Never")
    return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True, timeout=timeout, env=env)


def publish(note: str = "update dashboards", force: bool = False) -> str:
    try:
        if not force and STAMP.exists() and time.time() - STAMP.stat().st_mtime < MIN_GAP:
            return "skipped (pushed recently)"
        DOCS.mkdir(exist_ok=True)
        STAMP.parent.mkdir(exist_ok=True)
        for f in FILES:
            src = HERE / "reports" / f
            if src.exists():
                shutil.copyfile(src, DOCS / f)
        now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None) + dt.timedelta(hours=5, minutes=30)
        (DOCS / "index.html").write_text(INDEX.format(when=now.strftime("%d %b %H:%M")), encoding="utf-8")
        (DOCS / ".nojekyll").touch()
        _git("add", "docs")
        if _git("diff", "--cached", "--quiet").returncode == 0:
            return "nothing changed"
        _git("commit", "-m", f"{note} ({now:%Y-%m-%d %H:%M} IST)")
        r = _git("push", "origin", "HEAD:main")
        STAMP.touch()
        return "pushed" if r.returncode == 0 else f"push failed: {r.stderr.strip()[-300:]}"
    except Exception as exc:  # never break a trading session
        return f"publish error: {exc}"


if __name__ == "__main__":
    print(publish("manual publish", force=True))
