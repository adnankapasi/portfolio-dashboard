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
STOCKS = ["TCS", "TITAN", "HDFCBANK", "ASIANPAINT", "DIXON"]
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
        for pick in (xb[:1] + xb[-1:]) if xb else []:
            x = get(s, pick["xbrl"])
            if x is None:
                log(f"- XBRL {pick.get('toDate')}: download refused"); continue
            vals = read_xbrl(x.text)
            log(f"- XBRL for quarter {pick.get('toDate')}: read {vals or 'nothing (tags differ: needs a closer look)'}")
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
    fin = [n for n in names if re.search(r"financ|result|fundament", n, re.I)]
    for n in fin[:4]:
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
                txt = json.dumps(res, default=str)
                log(f"  - {n}{args}: {len(txt)} characters · start: `{txt[:300]}`")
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
