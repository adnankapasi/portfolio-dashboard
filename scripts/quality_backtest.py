"""Quality + pullback backtest (positional, weeks to months) on large and midcaps.

Run from GitHub: Actions -> Quality backtest -> Run workflow. Writes quality_backtest.md (no personal data).

Honesty rules built in:
- Fundamentals are used only from the day AFTER they were announced (point-in-time).
- Rules are chosen on 2019-07..2022-12 ("train") and then shown unchanged on 2023-01..today ("test").
- Costs: 0.25% per side (brokerage, STT, charges, slippage).
- Benchmarks: Nifty 50 buy-and-hold, and holding the SAME stock list equally (this second one has the same
  survivorship bias as the strategy, because both use today's large/mid list - so it's the fair comparison).
"""
import json
import math
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FUND = ROOT / "fundamentals"
TRAIN = ("2019-07-01", "2022-12-31")
TEST = ("2023-01-01", "2099-12-31")
COST = 0.0025
CAPITAL = 250000
SLOTS = 8
OUT = []


def log(s=""):
    print(s); OUT.append(s)


# ------------------------------------------------------------------ fundamentals
def pdt(x):
    for f in ("%d-%b-%Y %H:%M:%S", "%d-%b-%Y %H:%M", "%d-%b-%Y"):
        try:
            return datetime.strptime(str(x).strip(), f)
        except Exception:
            pass
    return None


def load_fund(sym):
    p = FUND / f"{sym}.json"
    if not p.exists():
        return None
    qs = json.loads(p.read_text()).get("quarters", [])
    rows = []
    for q in qs:
        if q.get("profit") is None or not q.get("period_end") or q.get("error"):
            continue
        a = pdt(q.get("announced"))
        if a is None:
            continue
        rows.append({"end": pd.Timestamp(q["period_end"]), "avail": pd.Timestamp(a.date()) + pd.Timedelta(days=1),
                     "nature": q.get("nature"), "rev": q.get("revenue") or q.get("total_income"), "profit": q["profit"]})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    # prefer consolidated; else standalone, per quarter
    df["pref"] = (df["nature"] == "consolidated").astype(int)
    df = df.sort_values(["end", "pref"]).groupby("end").tail(1).sort_values("end").reset_index(drop=True)
    df = df[df["end"].dt.month.isin([3, 6, 9, 12])]
    # drop impossible quarters: >20x away from the median of neighbours (unit mix-ups in filings)
    for col in ("rev", "profit"):
        v = df[col].abs()
        med = v.rolling(5, center=True, min_periods=3).median()
        bad = (med > 0) & ((v > med * 20) | ((v < med / 20) & (col == "rev")))
        df = df[~bad.fillna(False)]
    df = df[df["rev"].fillna(0) > 0]
    return df.reset_index(drop=True)


def quality_at(df, d):
    """Quality check using only quarters available on date d. Returns (passes, details)."""
    k = df[df["avail"] <= d]
    if len(k) < 8:
        return False, "too few quarters"
    k = k.tail(12)
    last4, prev4 = k.tail(4), k.iloc[-8:-4]
    # the last 8 must be roughly consecutive quarters (allow one gap)
    span = (k["end"].iloc[-1] - k["end"].iloc[-8]).days
    if span > 31 * 27:
        return False, "gaps"
    rev_ttm, rev_prev = last4["rev"].sum(), prev4["rev"].sum()
    p_ttm, p_prev = last4["profit"].sum(), prev4["profit"].sum()
    if rev_prev <= 0 or p_prev <= 0 or p_ttm <= 0:
        return False, "losses"
    if (k.tail(8)["profit"] <= 0).any():
        return False, "a loss in last 8 quarters"
    rg, pg = rev_ttm / rev_prev - 1, p_ttm / p_prev - 1
    margin = p_ttm / rev_ttm
    m8 = (k.tail(8)["profit"] / k.tail(8)["rev"]).replace([np.inf, -np.inf], np.nan).dropna()
    stab = m8.std() / m8.mean() if len(m8) >= 6 and m8.mean() > 0 else 9
    yoy_q = k["profit"].iloc[-1] / k["profit"].iloc[-5] - 1 if len(k) >= 5 and k["profit"].iloc[-5] > 0 else -1
    ok = rg >= 0.08 and pg >= 0.08 and margin >= 0.06 and stab <= 0.5 and yoy_q >= -0.15
    return ok, f"sales {rg:+.0%} profit {pg:+.0%} margin {margin:.0%} stability {stab:.2f} lastQ {yoy_q:+.0%}"


# ------------------------------------------------------------------ prices
def download(tickers, start):
    import yfinance as yf
    out = {}
    for i in range(0, len(tickers), 60):
        chunk = tickers[i:i + 60]
        d = yf.download(chunk, start=start, auto_adjust=True, progress=False, group_by="ticker", threads=True)
        for t in chunk:
            try:
                x = d[t] if len(chunk) > 1 else d
                x = x.dropna(subset=["Close"])
                if len(x) > 250:
                    out[t] = x[["Open", "High", "Low", "Close", "Volume"]]
            except Exception:
                pass
    return out


def indicators(x):
    c = x["Close"]
    x = x.copy()
    x["sma50"] = c.rolling(50).mean(); x["sma200"] = c.rolling(200).mean()
    d = c.diff(); up = d.clip(lower=0).ewm(alpha=1 / 14).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1 / 14).mean()
    x["rsi"] = 100 - 100 / (1 + up / dn)
    x["vol20"] = x["Volume"].rolling(20).mean()
    x["low10"] = x["Low"].rolling(10).min()
    return x


# ------------------------------------------------------------------ strategy
def signals(x, P):
    """Pullback-in-uptrend entry signal for every day (enter next day's open). Vectorised."""
    trend = (x["Close"] > x["sma200"]) & (x["sma50"] > x["sma50"].shift(10)) & (x["sma50"] > x["sma200"])
    near = (x["Low"] <= x["sma50"] * (1 + P["near"])).astype(float).rolling(5).max().shift(1) > 0
    cooled = x["rsi"].rolling(5).min().shift(1) <= P["rsi"]
    turn = (x["Close"] > x["High"].shift(1)) & (x["Volume"] > x["vol20"] * P["volx"])
    return (trend & near & cooled & turn).fillna(False)


def run(px, fund, nifty, start, end, P, use_quality=True, use_market=True):
    dates = nifty.loc[start:end].index
    closes = pd.DataFrame({s: x["Close"] for s, x in px.items()}).reindex(nifty.index).ffill()
    sig = pd.DataFrame({s: signals(x, P) for s, x in px.items()}).reindex(nifty.index).fillna(False)
    ext = pd.DataFrame({s: x["Close"] / x["sma50"] for s, x in px.items()}).reindex(nifty.index)
    cash, pos, trades, curve = CAPITAL, {}, [], []
    qcache, qmonth = set(), None
    nsma = nifty["Close"].rolling(200).mean()
    for di, d in enumerate(dates):
        if use_quality and qmonth != (d.year, d.month):
            qmonth = (d.year, d.month)
            qcache = {s for s, f in fund.items() if f is not None and quality_at(f, d)[0]}
        for s in list(pos):
            x = px[s]
            if d not in x.index:
                continue
            r = x.loc[d]; p = pos[s]; p["days"] += 1
            exit_px = None
            if r["Open"] <= p["stop"]:
                exit_px, why = r["Open"], "stop"
            elif r["Low"] <= p["stop"]:
                exit_px, why = p["stop"], "stop"
            elif r["High"] >= p["target"]:
                exit_px, why = max(p["target"], r["Open"]), "target"
            elif r["Close"] < r["sma200"]:
                exit_px, why = r["Close"], "trend broke"
            elif p["days"] >= P["maxdays"]:
                exit_px, why = r["Close"], "time"
            if exit_px is not None:
                cash += p["qty"] * exit_px * (1 - COST)
                trades.append({"sym": s, "in": p["date"], "out": d, "ret": exit_px * (1 - COST) / (p["entry"] * (1 + COST)) - 1, "why": why})
                del pos[s]
        if di > 0 and len(pos) < SLOTS:
            y = dates[di - 1]
            if (not use_market) or (nifty.loc[y, "Close"] > nsma.loc[y]):
                row = sig.loc[y]
                cands = [s for s in row.index[row.values] if s not in pos and (not use_quality or s in qcache)
                         and d in px[s].index and px[s].index.get_loc(d) > 210]
                cands.sort(key=lambda s: ext.loc[y, s])
                for s in cands[: SLOTS - len(pos)]:
                    x = px[s]; o = x.loc[d, "Open"]
                    stop = max(x.loc[y, "low10"] * 0.99, o * (1 - P["maxrisk"]))
                    if not (stop < o):
                        continue
                    equity = cash + sum(q["qty"] * closes.loc[y, t] for t, q in pos.items())
                    qty = math.floor(min(equity / SLOTS, cash) / (o * (1 + COST)))
                    if qty < 1:
                        continue
                    cash -= qty * o * (1 + COST)
                    pos[s] = {"qty": qty, "entry": o, "stop": stop, "target": o * (1 + P["target"]), "date": d, "days": 0}
        curve.append((d, cash + sum(q["qty"] * closes.loc[d, t] for t, q in pos.items())))
    return pd.Series(dict(curve)), pd.DataFrame(trades)


def stats(curve, trades=None):
    if len(curve) < 20:
        return {}
    yrs = (curve.index[-1] - curve.index[0]).days / 365.25
    cagr = (curve.iloc[-1] / curve.iloc[0]) ** (1 / yrs) - 1 if yrs > 0 else 0
    dd = (curve / curve.cummax() - 1).min()
    out = {"CAGR": f"{cagr:+.1%}", "Worst fall": f"{dd:.0%}"}
    if trades is not None:
        n = len(trades)
        out.update({"Trades": n, "Win rate": f"{(trades['ret'] > 0).mean():.0%}" if n else "-",
                    "Avg trade": f"{trades['ret'].mean():+.1%}" if n else "-"})
    return out


def hold_equal(px, start, end):
    closes = pd.DataFrame({s: x["Close"] for s, x in px.items()}).loc[start:end]
    closes = closes.dropna(axis=1, thresh=int(len(closes) * 0.9)).ffill()
    rel = closes / closes.iloc[0]
    return rel.mean(axis=1) * CAPITAL


def table(rows):
    keys = list(rows[0][1].keys()) if rows else []
    lines = ["| | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for name, st in rows:
        lines.append(f"| {name} | " + " | ".join(str(st.get(k, "-")) for k in keys) + " |")
    return "\n".join(lines)


# ------------------------------------------------------------------ main
def main():
    uni = pd.read_csv(ROOT / "scripts" / "universe_cache.csv")
    uni = uni[uni["cap"].isin(["Large", "Mid"])]
    syms = uni["symbol"].astype(str).tolist()
    fund = {s: load_fund(s) for s in syms}
    usable = {s: f for s, f in fund.items() if f is not None and len(f) >= 8}
    log(f"# Quality + pullback backtest · {datetime.utcnow():%Y-%m-%d}\n")
    log(f"Large + mid caps: {len(syms)} · with usable quarterly results: **{len(usable)}**\n")

    import yfinance as yf
    px = download([s + ".NS" for s in usable], "2018-06-01")
    px = {k.replace(".NS", ""): indicators(v) for k, v in px.items()}
    nifty = yf.download("^NSEI", start="2018-06-01", auto_adjust=True, progress=False)
    if isinstance(nifty.columns, pd.MultiIndex):
        nifty.columns = nifty.columns.get_level_values(0)
    log(f"Price history found for {len(px)} stocks · Nifty days: {len(nifty)}\n")
    fund = {s: usable[s] for s in px}

    # how many stocks pass the quality check over time
    samples = []
    for d in pd.date_range("2019-07-01", datetime.utcnow(), freq="6MS"):
        samples.append(f"{d:%b %Y}: {sum(quality_at(f, d)[0] for f in fund.values())}")
    log("Stocks passing the quality check: " + " · ".join(samples) + "\n")

    base = {"near": 0.02, "rsi": 50, "volx": 1.0, "target": 0.18, "maxrisk": 0.10, "maxdays": 60}
    variants = {
        "A: base (target +18%, 60 days)": base,
        "B: target +12%, 40 days": {**base, "target": 0.12, "maxdays": 40},
        "C: target +25%, 90 days": {**base, "target": 0.25, "maxdays": 90},
        "D: deeper pullback (RSI ≤ 45)": {**base, "rsi": 45},
        "E: volume confirmation 1.3×": {**base, "volx": 1.3},
    }

    log("## 1. Train period (Jul 2019 – Dec 2022): choosing the rules\n")
    rows, best, best_cagr = [], None, -9
    for name, P in variants.items():
        c, t = run(px, fund, nifty, *TRAIN, P)
        st = stats(c, t); rows.append((name, st))
        cg = float(st.get("CAGR", "-99%").strip("%+")) if st else -99
        if cg > best_cagr:
            best, best_cagr = name, cg
    rows.append(("Nifty 50 (hold)", stats(nifty["Close"].loc[TRAIN[0]:TRAIN[1]] / nifty["Close"].loc[TRAIN[0]:].iloc[0] * CAPITAL)))
    rows.append(("Same stocks, held equally", stats(hold_equal(px, *TRAIN))))
    log(table(rows))
    log(f"\nChosen on train data: **{best}**\n")

    P = variants[best]
    log("## 2. Test period (Jan 2023 – today): the honest check, rules unchanged\n")
    c, t = run(px, fund, nifty, *TEST, P)
    c2, t2 = run(px, fund, nifty, *TEST, P, use_quality=False)
    c3, t3 = run(px, fund, nifty, *TEST, P, use_market=False)
    rows = [(f"Strategy ({best[:1]})", stats(c, t)),
            ("Same, WITHOUT fundamentals filter", stats(c2, t2)),
            ("Same, WITHOUT market-mood filter", stats(c3, t3)),
            ("Nifty 50 (hold)", stats(nifty["Close"].loc[TEST[0]:] / nifty["Close"].loc[TEST[0]:].iloc[0] * CAPITAL)),
            ("Same stocks, held equally", stats(hold_equal(px, TEST[0], TEST[1])))]
    log(table(rows))
    if len(t):
        log("\nHow trades ended (test): " + ", ".join(f"{k} {v}" for k, v in t["why"].value_counts().items()))
        by_year = t.assign(y=pd.to_datetime(t["out"]).dt.year).groupby("y")["ret"].agg(["count", "mean"])
        log("By year (test): " + " · ".join(f"{y}: {int(r['count'])} trades, avg {r['mean']:+.1%}" for y, r in by_year.iterrows()))
    log("\n## Notes\n- Nifty 50 here is the price index (no dividends, about 1.2%/yr less than the total-return index).")
    log("- The stock list is today's large/mid caps, which flatters any strategy using it (stocks that fell out are missing). "
        "'Same stocks, held equally' has the same flaw, so compare the strategy mainly against that row.")
    log(f"- Costs 0.25% per side · capital ₹{CAPITAL:,} · up to {SLOTS} positions, equal size.")
    (ROOT / "quality_backtest.md").write_text("\n".join(OUT))


if __name__ == "__main__":
    sys.exit(main())
