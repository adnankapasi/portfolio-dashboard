"""Feasibility test: can we get historical quarterly results (with announcement dates) from NSE for free?

Run from GitHub: Actions -> Fundamentals test -> Run workflow. Writes fund_test_summary.md (no personal data).
Checks, for 5 stocks: how many quarterly filings NSE lists, the oldest one, whether each has an
announcement date, and whether a filing's XBRL file can be read (revenue / profit / EPS).
"""
import importlib
import json
import re
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
NSE = "https://www.nseindia.com"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36",
           "Accept": "application/json,text/html,*/*", "Accept-Language": "en-US,en;q=0.9"}
STOCKS = ["TCS", "TITAN", "HDFCBANK"]
OUT = []


def log(s=""):
    print(s); OUT.append(s)


def session():
    s = requests.Session(); s.headers.update(HEADERS)
    s.get(NSE + "/", timeout=20)
    s.get(NSE + "/companies-listing/corporate-filings-financial-results", timeout=20)
    return s


def get(s, url, tries=3):
    for i in range(tries):
        try:
            r = s.get(url, timeout=30, headers={"Referer": NSE + "/companies-listing/corporate-filings-financial-results"})
            if r.status_code == 200:
                return r
            log(f"  HTTP {r.status_code} for {url[:110]}")
        except Exception as ex:
            log(f"  error {ex} for {url[:110]}")
        time.sleep(3 + 3 * i)
    return None


def pdate(x):
    for f in ("%d-%b-%Y %H:%M:%S", "%d-%b-%Y %H:%M", "%d-%b-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(str(x).strip(), f)
        except Exception:
            pass
    return None


TAGS = {"revenue": ["RevenueFromOperations", "Revenue", "TotalRevenueFromOperations", "InterestEarned"],
        "profit": ["ProfitLossForPeriod", "ProfitLossForThePeriod", "ProfitLoss", "NetProfitLossForThePeriod"],
        "eps": ["BasicEarningsLossPerShareFromContinuingOperations", "BasicEarningsPerShare", "BasicEarningsLossPerShare"]}


def read_xbrl(text):
    out = {}
    for k, names in TAGS.items():
        for n in names:
            m = re.search(rf"<[^>]*:{n}\b[^>]*contextRef=\"([^\"]+)\"[^>]*>([-0-9.Ee]+)<", text)
            if m:
                out[k] = float(m.group(2)); break
    return out


def nse_direct():
    log("## 1. NSE results filings, read directly\n")
    try:
        s = session()
    except Exception as ex:
        log(f"Could not open an NSE session: {ex}"); return
    for sym in STOCKS:
        log(f"### {sym}")
        r = get(s, f"{NSE}/api/corporates-financial-results?index=equities&symbol={sym}&period=Quarterly")
        if not r:
            log("- NSE refused the list of filings\n"); continue
        try:
            rows = r.json()
            rows = rows.get("data", rows) if isinstance(rows, dict) else rows
        except Exception:
            log(f"- Not JSON: {r.text[:200]!r}\n"); continue
        if not rows:
            log("- NSE returned no filings\n"); continue
        keys = sorted(rows[0].keys())
        log(f"- Filings listed: **{len(rows)}**")
        log(f"- Fields: `{', '.join(keys)}`")
        per = [pdate(x.get("toDate") or x.get("periodEnded") or x.get("period")) for x in rows]
        ann = [pdate(x.get("broadCastDate") or x.get("filingDate") or x.get("exchdisstime") or x.get("relatingTo")) for x in rows]
        per_ok = [p for p in per if p]
        log(f"- Oldest quarter: **{min(per_ok).date() if per_ok else '?'}** · newest: {max(per_ok).date() if per_ok else '?'}")
        log(f"- Filings with an announcement date: **{sum(1 for a in ann if a)} of {len(rows)}**")
        xb = [x for x in rows if str(x.get("xbrl") or "").startswith("http")]
        log(f"- Filings with an XBRL file link: **{len(xb)} of {len(rows)}**")
        log(f"- Sample filing: `{json.dumps(rows[0], default=str)[:400]}`")
        real = [x for x in rows if str(x.get("xbrl") or "").startswith("http") and not str(x.get("xbrl")).rstrip("/").endswith("-")]
        byyear = {}
        for x in rows:
            p = pdate(x.get("toDate"))
            if p:
                ok = x in real
                y = byyear.setdefault(p.year, [0, 0]); y[0] += ok; y[1] += 1
        log("- Readable data file by year (have/total): " + ", ".join(f"{y}: {a}/{b}" for y, (a, b) in sorted(byyear.items())))
        types = {}
        for x in rows:
            k = f"{x.get('consolidated')}/{x.get('period')}"
            types[k] = types.get(k, 0) + 1
        log(f"- Filing types: {types}")
        first_real = min((pdate(x.get('toDate')) for x in real if pdate(x.get('toDate'))), default=None)
        mid = [x for x in real if pdate(x.get("toDate")) and pdate(x.get("toDate")).year == (first_real.year if first_real else 0)]
        for pick in (real[:1] + mid[:1]) if real else []:
            x = get(s, pick["xbrl"])
            if x is None:
                log(f"- XBRL {pick.get('toDate')}: download refused"); continue
            vals = read_xbrl(x.text)
            log(f"- XBRL for quarter {pick.get('toDate')}: read {vals or 'nothing (tags differ: needs a closer look)'}")
        for ep in (f"/api/integrated-filing-results?index=equities&symbol={sym}&period=Quarterly",
                   f"/api/corporates-financial-results?index=equities&symbol={sym}&period=Quarterly&from_date=01-01-2025&to_date=23-12-2026",
                   f"/api/integrated-filing?index=equities&symbol={sym}"):
            r2 = get(s, NSE + ep, tries=1)
            if r2:
                t = r2.text
                log(f"- `{ep.split('?')[0]}` ({'dated' if 'from_date' in ep else 'plain'}): {len(t)} chars · 2025/2026 mentioned: {('2025' in t) or ('2026' in t)} · start `{t[:200]}`")
        log("")
        time.sleep(2)


def library():
    log("## 2. The niftyterminal library\n")
    try:
        nt = importlib.import_module("niftyterminal")
    except Exception as ex:
        log(f"Not installed / import failed: {ex}"); return
    names = [n for n in dir(nt) if not n.startswith("_")]
    log(f"Functions: `{', '.join(names)}`\n")
    import inspect
    fin = ["get_stock_financials", "get_stock_balance_sheet", "get_stock_cash_flow"]
    for n in fin:
        f = getattr(nt, n)
        if not callable(f):
            continue
        try:
            import inspect
            log(f"- `{n}{inspect.signature(f)}`")
        except Exception:
            pass
        for args in (("TCS",), ()):
            try:
                res = f(*args)
                if inspect.iscoroutine(res):
                    import asyncio
                    res = asyncio.run(res)
                txt = json.dumps(res, default=str)
                log(f"  - {n}{args}: {len(txt)} characters · start: `{txt[:600]}`")
                dates = sorted(set(re.findall(r"(20\d\d-\d\d-\d\d|\d\d-[A-Z][a-z]{2}-20\d\d)", txt)))
                log(f"  - dates found: {len(dates)} · first {dates[:3]} · last {dates[-3:]}")
                break
            except TypeError:
                continue
            except Exception as ex:
                log(f"  - {n}{args}: error {type(ex).__name__}: {str(ex)[:150]}"); break


def main():
    log(f"# Fundamentals feasibility test · {datetime.utcnow():%Y-%m-%d %H:%M} UTC\n")
    for part in (nse_direct, library):
        try:
            part()
        except Exception:
            log("```\n" + traceback.format_exc()[-1500:] + "\n```")
        log("")
    (ROOT / "fund_test_summary.md").write_text("\n".join(OUT))
    print("\nSaved fund_test_summary.md")


if __name__ == "__main__":
    sys.exit(main())
