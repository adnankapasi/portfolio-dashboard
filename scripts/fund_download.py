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


LABELS = {"revenue": [r"^revenue from operations$", r"^revenue from operations", r"^interest earned", r"^total revenue from operations"],
          "total_income": [r"^total income$", r"^total income"],
          "profit": [r"^total profit \(loss\) for (the )?period$", r"^profit \(loss\) for (the )?period$", r"^net profit \(loss\) for (the )?period",
                     r"^profit \(loss\) for (the )?period", r"^total profit \(loss\) for (the )?period"],
          "eps": [r"^basic earnings \(loss\) per share from continuing and discontinued operations",
                  r"^basic earnings \(loss\) per share from continuing operations", r"^basic earnings per share", r"^basic eps"]}
SCALE = {"lakh": 5, "lac": 5, "crore": 7, "million": 6, "thousand": 3, "billion": 9}


def cell_text(c):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", c))).strip()


def parse_html_table(text):
    """Integrated filings shown as an HTML page of tables ('IndAS Details'): label cell, then 3-month value."""
    rows = []
    for tr in re.findall(r"<tr\b[^>]*>(.*?)</tr\s*>", text, re.S | re.I):
        cells = [cell_text(c) for c in re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]\s*>", tr, re.S | re.I)]
        if cells:
            rows.append(cells)
    scale = 0
    for cells in rows:
        if any("rounding" in c.lower() for c in cells):
            unit = " ".join(cells[1:]).lower() or " ".join(cells).lower()
            scale = 0 if re.search(r"actual|rupees?\b(?!.*(lakh|crore|million|thousand))", unit) else \
                next((v for k, v in SCALE.items() if k in unit), 0)
            break
    out = {}
    for key, pats in LABELS.items():
        for pat in pats:
            for cells in rows:
                lab = next((i for i, c in enumerate(cells) if re.search(pat, c.lower())), None)
                if lab is None:
                    continue
                for c in cells[lab + 1:]:
                    v = c.replace(",", "").strip()
                    neg = v.startswith("(") and v.endswith(")")
                    v = v.strip("()")
                    if re.fullmatch(r"-?\d+(\.\d+)?", v):
                        digits = len(v.lstrip("-").split(".")[0])
                        # 10+ digits is already in rupees: no company reports ₹10 lakh crore a quarter in lakhs
                        x = float(v) * (1 if key == "eps" or digits >= 10 else 10 ** scale)
                        out[key] = -x if neg else x
                        break
                if key in out:
                    break
            if key in out:
                break
    return out


ELEM = re.compile(r'<([\w:.-]+)\b([^>]*?\bname\s*=\s*"[\w.-]+:(\w+)"[^>]*)>(.*?)</\1\s*>', re.S | re.I)


def parse_ixbrl(text):
    """Inline XBRL (integrated filings). Accepts any element with name="prefix:Tag" (ix:nonFraction etc.)."""
    found = {}
    for m in ELEM.finditer(text):
        local = m.group(3)
        if local not in found:
            found[local] = (m.group(2), m.group(4))
    out = {}
    for k, names in TAGS.items():
        for n in names:
            hit = next((found[x] for x in found if x.lower() == n.lower()), None)
            if not hit:
                continue
            attrs, raw = hit
            val = html.unescape(re.sub(r"<[^>]+>", "", raw)).strip()
            if k.startswith("period"):
                out[k] = val
            else:
                sc = re.search(r'scale\s*=\s*"(-?\d+)"', attrs, re.I)
                neg = bool(re.search(r'sign\s*=\s*"-"', attrs)) or (val.startswith("(") and val.endswith(")"))
                out[k] = num(val.strip("()"), sc.group(1) if sc else 0, "-" if neg else "")
            break
    if not any(k in out for k in ("revenue", "profit")):
        out = {**parse_xbrl(text), **out}
    if not any(k in out for k in ("revenue", "profit")):
        out = {**parse_html_table(text), **{k: v for k, v in out.items() if k != "debug"}}
    if not any(k in out for k in ("revenue", "profit")):
        names = sorted({x for x in found if re.search(r"revenue|profit|earning|income", x, re.I)})[:20]
        out["debug"] = {"length": len(text), "elements": len(found), "names": names, "head": text[:300]}
    return out


def find(d, *words):
    """First value whose key contains all words (case-insensitive)."""
    for k, v in d.items():
        if all(w in k.lower() for w in words):
            return v
    return None


# ------------------------------------------------------------------ per stock
def stock(nse, sym, existing=None):
    from urllib.parse import quote
    q_sym = quote(sym, safe='')
    quarters, notes = [], []
    # 1) older format (2017 - Dec 2024): reuse what an earlier run already read
    old = [q for q in (existing or {}).get("quarters", []) if q.get("format") == "xbrl" and q.get("profit") is not None]
    if len(old) >= 12:
        quarters = old
        r = None
    else:
        r = nse.get(f"{NSE}/api/corporates-financial-results?index=equities&symbol={q_sym}&period=Quarterly")
    rows = []
    if old and len(old) >= 12:
        pass
    elif r:
        try:
            rows = r.json(); rows = rows.get("data", rows) if isinstance(rows, dict) else rows
        except Exception:
            notes.append("old list not JSON")
    else:
        notes.append("old list refused")
    if len(old) >= 12:
        rows = []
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
            vals = parse_xbrl(f.text)
            if not any(k in vals for k in ("revenue", "profit")):
                vals = parse_ixbrl(f.text)  # some older filings are web-page tables too
            q.update({k: v for k, v in vals.items() if not k.startswith("period")})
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
        if "GOVERNANCE" in url.upper():
            continue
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
    """Good enough: at least 12 quarters with profit figures, and the 2025+ results read too."""
    qs = d.get("quarters", [])
    new = [q for q in qs if q.get("format") == "integrated" and "GOVERNANCE" not in str(q.get("source", "")).upper()]
    sane = all(abs(q.get(k) or 0) < 1e15 for q in qs for k in ("revenue", "total_income", "profit"))  # < ₹1 crore crore
    return sum(1 for q in qs if q.get("profit") is not None) >= 12 and all(q.get("profit") is not None for q in new) and sane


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
    ran = newly = 0
    for s in todo[:BATCH]:
        if minutes() > MAX_MINUTES:
            print("Time limit reached, stopping here (next run carries on)."); break
        try:
            p = OUT / f"{s}.json"
            d = stock(nse, s, json.loads(p.read_text()) if p.exists() else None)
        except Exception as ex:
            d = {"symbol": s, "quarters": [], "notes": [f"error {type(ex).__name__}: {ex}"]}
        (OUT / f"{s}.json").write_text(json.dumps(d, separators=(",", ":"), default=str))
        n = sum(1 for q in d["quarters"] if q.get("profit") is not None)
        first = min((q["period_end"] for q in d["quarters"] if q.get("period_end")), default="-")
        last = max((q["period_end"] for q in d["quarters"] if q.get("period_end")), default="-")
        print(f"{s:<12} {n:>3} quarters with profit · {first} to {last} · {', '.join(d['notes']) or 'ok'}  [{minutes():.0f} min]")
        (done if ok(d) else failed).append(s)
        ran += 1
        newly += ok(d)
    dbg = []
    for s in syms[:]:
        p = OUT / f"{s}.json"
        if p.exists():
            for q in json.loads(p.read_text()).get("quarters", []):
                if q.get("debug"):
                    dbg.append(f"- {s} {q.get('period_end')}: {json.dumps(q['debug'])[:600]}"); break
        if len(dbg) >= 3:
            break
    left = [s for s in syms if s not in done]
    lines = [f"# Fundamentals download · updated {datetime.utcnow():%Y-%m-%d %H:%M} UTC", "",
             f"- Large + mid caps: **{len(syms)}**", f"- Done: **{len([s for s in syms if s in done])}**",
             f"- Still to do or incomplete: **{len(left)}**", f"- This run: {ran} stocks in {minutes():.0f} minutes", ""]
    if failed:
        lines += ["Incomplete this run (will be retried next run):", ", ".join(failed), ""]
    if dbg:
        lines += ["Files that couldn't be read (for fixing the reader):"] + dbg + [""]
    lines += ["Run the workflow again until 'Still to do' is 0 (a few may stay incomplete: new listings with little history)."
              if left else "✅ All done."]
    (OUT / "_progress.md").write_text("\n".join(lines))
    # tell the workflow whether to start another run: only if work is left AND this run got something done
    retry_only = set(left) <= set(failed)  # nothing new left, only stubborn ones
    go = bool(left) and newly > 0 and not retry_only
    (OUT / "_continue").write_text("yes" if go else "no")
    print(f"Newly completed this run: {newly}. Start another run: {'yes' if go else 'no'}")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
