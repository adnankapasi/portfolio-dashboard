"""Download quarterly results (2017 onwards) for large and midcap stocks from NSE's official filings.

Run from GitHub: Actions -> Fundamentals download -> Run workflow. Each run does up to BATCH stocks and
carries on where the previous run stopped. Saves fundamentals/<SYMBOL>.json (public company data only)
and fundamentals/_progress.md (what's done, what failed).

Per quarter it keeps: period end, announcement date/time (so a backtest only uses results that were public),
consolidated or standalone, revenue, total income, profit, EPS, and the source file.
"""
import html
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "fundamentals"
NSE = "https://www.nseindia.com"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36",
           "Accept": "application/json,text/html,*/*", "Accept-Language": "en-US,en;q=0.9"}
BATCH = int(os.environ.get("BATCH", "40"))
MAX_MINUTES = float(os.environ.get("MAX_MINUTES", "300"))
FROM_YEAR = 2017
PAUSE = 0.8
START = time.time()

TAGS = {"revenue": ["RevenueFromOperations", "TotalRevenueFromOperations", "InterestEarned", "Revenue"],
        "total_income": ["Income", "TotalIncome"],
        "profit": ["ProfitLossForPeriod", "ProfitLossForThePeriod", "NetProfitLossForThePeriod", "ProfitLoss"],
        "eps": ["BasicEarningsLossPerShareFromContinuingOperations", "BasicEarningsPerShare",
                "BasicEarningsLossPerShareFromContinuingAndDiscontinuedOperations", "BasicEarningsLossPerShare"],
        "period_end": ["DateOfEndOfReportingPeriod"],
        "period_start": ["DateOfStartOfReportingPeriod"]}


# ------------------------------------------------------------------ helpers
def minutes():
    return (time.time() - START) / 60


def pdate(x):
    for f in ("%d-%b-%Y %H:%M:%S", "%d-%b-%Y %H:%M", "%d-%b-%Y", "%Y-%m-%d", "%d %b %Y"):
        try:
            return datetime.strptime(str(x).strip(), f)
        except Exception:
            pass
    return None


class Nse:
    def __init__(self):
        self.s = None
        self.refresh()

    def refresh(self):
        self.s = requests.Session(); self.s.headers.update(HEADERS)
        for u in ("/", "/companies-listing/corporate-filings-financial-results"):
            try:
                self.s.get(NSE + u, timeout=20)
            except Exception:
                pass

    def get(self, url, tries=4):
        for i in range(tries):
            time.sleep(PAUSE + 2 * i)
            try:
                r = self.s.get(url, timeout=40, headers={"Referer": NSE + "/companies-listing/corporate-filings-financial-results"})
                if r.status_code == 200:
                    return r
                if r.status_code in (401, 403):
                    self.refresh()
                elif r.status_code == 404:
                    return None
            except Exception:
                pass
        return None


def num(v, scale=0, sign=""):
    v = str(v).replace(",", "").strip()
    if v in ("", "-"):
        return None
    try:
        x = float(v) * (10 ** int(scale or 0))
        return -x if sign == "-" else x
    except Exception:
        return None


def parse_xbrl(text):
    """Plain XBRL (old filings): <prefix:Tag contextRef="..">value</prefix:Tag>. First occurrence = current quarter."""
    out = {}
    for k, names in TAGS.items():
        for n in names:
            m = re.search(rf"<[\w-]+:{n}\b[^>]*>([^<]+)<", text)
            if m:
                out[k] = m.group(1).strip() if k.startswith("period") else num(m.group(1))
                break
    return out


def parse_ixbrl(text):
    """Inline XBRL (integrated filings): <ix:nonFraction name="x:Tag" scale=".." sign="-">1,234</ix:nonFraction>."""
    out = {}
    for k, names in TAGS.items():
        for n in names:
            if k.startswith("period"):
                m = re.search(rf'<ix:nonNumeric[^>]*name="[\w-]+:{n}"[^>]*>(.*?)</ix:nonNumeric>', text, re.S)
                if m:
                    out[k] = re.sub(r"<[^>]+>", "", html.unescape(m.group(1))).strip()
                    break
                continue
            m = re.search(rf'<ix:nonFraction([^>]*name="[\w-]+:{n}"[^>]*)>(.*?)</ix:nonFraction>', text, re.S)
            if m:
                attrs, val = m.group(1), re.sub(r"<[^>]+>", "", m.group(2))
                sc = re.search(r'scale="(-?\d+)"', attrs); sg = re.search(r'sign="(-)"', attrs)
                out[k] = num(val, sc.group(1) if sc else 0, sg.group(1) if sg else "")
                break
    if not out:  # some integrated files are plain XBRL
        out = parse_xbrl(text)
    return out


def find(d, *words):
    """First value whose key contains all words (case-insensitive)."""
    for k, v in d.items():
        if all(w in k.lower() for w in words):
            return v
    return None


# ------------------------------------------------------------------ per stock
def stock(nse, sym):
    from urllib.parse import quote
    q_sym = quote(sym, safe='')
    quarters, notes = [], []
    # 1) older format (2017 - Dec 2024)
    r = nse.get(f"{NSE}/api/corporates-financial-results?index=equities&symbol={q_sym}&period=Quarterly")
    rows = []
    if r:
        try:
            rows = r.json(); rows = rows.get("data", rows) if isinstance(rows, dict) else rows
        except Exception:
            notes.append("old list not JSON")
    else:
        notes.append("old list refused")
    for x in rows or []:
        end = pdate(x.get("toDate"))
        url = str(x.get("xbrl") or "")
        if not end or end.year < FROM_YEAR or not url.startswith("http") or url.rstrip("/").endswith("-"):
            continue
        q = {"period_end": end.strftime("%Y-%m-%d"), "announced": str(x.get("broadCastDate") or x.get("filingDate") or ""),
             "nature": "consolidated" if str(x.get("consolidated", "")).lower().startswith("consol") else "standalone",
             "audited": x.get("audited"), "source": url, "format": "xbrl"}
        f = nse.get(url, tries=3)
        if f is None:
            q["error"] = "file refused"
        else:
            q.update({k: v for k, v in parse_xbrl(f.text).items() if not k.startswith("period")})
        quarters.append(q)
    # 2) integrated filings (2025 onwards)
    r = nse.get(f"{NSE}/api/integrated-filing-results?index=equities&symbol={q_sym}&period=Quarterly")
    irows = []
    if r:
        try:
            j = r.json(); irows = j.get("data", j) if isinstance(j, dict) else j
        except Exception:
            notes.append("integrated list not JSON")
    else:
        notes.append("integrated list refused")
    for x in irows or []:
        if not isinstance(x, dict):
            continue
        url = next((str(v) for k, v in x.items() if "xbrl" in k.lower() and str(v).startswith("http")), "")
        ann = x.get("broadcast_Date") or find(x, "broadcast") or find(x, "creation")
        q = {"announced": str(ann or ""), "nature": "consolidated" if str(x.get("consolidated") or "").lower().startswith("consol") else
             ("standalone" if x.get("consolidated") else "unknown"), "audited": x.get("audited"), "source": url, "format": "integrated"}
        end = pdate(find(x, "period", "end") or find(x, "to", "date") or find(x, "qe_date") or "")
        if url:
            f = nse.get(url, tries=3)
            if f is None:
                q["error"] = "file refused"
            else:
                vals = parse_ixbrl(f.text)
                end = end or pdate(vals.get("period_end"))
                q.update({k: v for k, v in vals.items() if not k.startswith("period")})
        else:
            q["error"] = "no data file"
        if end is None:
            q.setdefault("error", "no period end")
            q["keys"] = sorted(x.keys())  # for debugging the integrated format
        q["period_end"] = end.strftime("%Y-%m-%d") if end else None
        quarters.append(q)
    # de-duplicate: same period + nature, keep the latest announcement (revisions)
    best = {}
    for q in quarters:
        k = (q.get("period_end"), q.get("nature"))
        a = pdate(q.get("announced")) or datetime(1900, 1, 1)
        if k not in best or a > (pdate(best[k].get("announced")) or datetime(1900, 1, 1)):
            best[k] = q
    qs = sorted(best.values(), key=lambda q: (q.get("period_end") or "", q.get("nature")))
    return {"symbol": sym, "downloaded": datetime.utcnow().strftime("%Y-%m-%d %H:%M"), "quarters": qs, "notes": notes}


def ok(d):
    """Good enough: at least 12 quarters with profit figures."""
    return sum(1 for q in d.get("quarters", []) if q.get("profit") is not None) >= 12


# ------------------------------------------------------------------ main
def main():
    uni = pd.read_csv(ROOT / "scripts" / "universe_cache.csv")
    sym_col = next(c for c in uni.columns if c.lower() in ("symbol", "ticker"))
    syms = uni[uni["cap"].isin(["Large", "Mid"])][sym_col].astype(str).tolist()
    OUT.mkdir(exist_ok=True)
    done, failed, todo = [], [], []
    for s in syms:
        p = OUT / f"{s}.json"
        if p.exists() and ok(json.loads(p.read_text())):
            done.append(s)
        else:
            todo.append(s)
    print(f"Large + mid caps: {len(syms)} · already done: {len(done)} · to do: {len(todo)} · this run: up to {BATCH}")
    nse = Nse()
    ran = 0
    for s in todo[:BATCH]:
        if minutes() > MAX_MINUTES:
            print("Time limit reached, stopping here (next run carries on)."); break
        try:
            d = stock(nse, s)
        except Exception as ex:
            d = {"symbol": s, "quarters": [], "notes": [f"error {type(ex).__name__}: {ex}"]}
        (OUT / f"{s}.json").write_text(json.dumps(d, separators=(",", ":"), default=str))
        n = sum(1 for q in d["quarters"] if q.get("profit") is not None)
        first = min((q["period_end"] for q in d["quarters"] if q.get("period_end")), default="-")
        last = max((q["period_end"] for q in d["quarters"] if q.get("period_end")), default="-")
        print(f"{s:<12} {n:>3} quarters with profit · {first} to {last} · {', '.join(d['notes']) or 'ok'}  [{minutes():.0f} min]")
        (done if ok(d) else failed).append(s)
        ran += 1
    left = [s for s in syms if s not in done]
    lines = [f"# Fundamentals download · updated {datetime.utcnow():%Y-%m-%d %H:%M} UTC", "",
             f"- Large + mid caps: **{len(syms)}**", f"- Done: **{len([s for s in syms if s in done])}**",
             f"- Still to do or incomplete: **{len(left)}**", f"- This run: {ran} stocks in {minutes():.0f} minutes", ""]
    if failed:
        lines += ["Incomplete this run (will be retried next run):", ", ".join(failed), ""]
    lines += ["Run the workflow again until 'Still to do' is 0 (a few may stay incomplete: new listings with little history)."
              if left else "✅ All done."]
    (OUT / "_progress.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
