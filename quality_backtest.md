# Quality + pullback backtest · 2026-12-25

Large + mid caps: 250 · with usable quarterly results: **227**

Price history found for 227 stocks · Nifty days: 2111

Stocks passing the quality check: Jul 2019: 0 · Jan 2020: 0 · Jul 2020: 13 · Jan 2021: 15 · Jul 2021: 35 · Jan 2022: 58 · Jul 2022: 50 · Jan 2023: 57 · Jul 2023: 62 · Jan 2024: 76 · Jul 2024: 80 · Jan 2025: 73 · Jul 2025: 69 · Jan 2026: 77 · Jul 2026: 83

## 1. Train period (Jul 2019 – Dec 2022): choosing the rules

| | CAGR | Worst fall | Trades | Win rate | Avg trade |
|---|---|---|---|---|---|
| A: base (target +18%, 60 days) | +0.6% | -25% | 123 | 33% | +0.3% |
| B: target +12%, 40 days | +1.9% | -22% | 159 | 44% | +0.5% |
| C: target +25%, 90 days | +6.3% | -18% | 92 | 34% | +1.8% |
| D: deeper pullback (RSI ≤ 45) | -0.9% | -25% | 92 | 30% | -0.1% |
| E: volume confirmation 1.3× | -0.4% | -22% | 99 | 34% | +0.0% |
| Nifty 50 (hold) | +12.8% | -38% | - | - | - |
| Same stocks, held equally | +32.6% | -37% | - | - | - |

Chosen on train data: **C: target +25%, 90 days**

## 2. Test period (Jan 2023 – today): the honest check, rules unchanged

| | CAGR | Worst fall | Trades | Win rate | Avg trade |
|---|---|---|---|---|---|
| Strategy (C) | +8.6% | -20% | 173 | 32% | +1.7% |
| Same, WITHOUT fundamentals filter | +9.8% | -16% | 161 | 35% | +1.9% |
| Same, WITHOUT market-mood filter | +7.2% | -27% | 225 | 29% | +1.2% |
| Nifty 50 (hold) | +8.6% | -16% | - | - | - |
| Same stocks, held equally | +26.1% | -21% | - | - | - |

How trades ended (test): stop 91, target 35, trend broke 25, time 22
By year (test): 2023: 45 trades, avg +5.6% · 2024: 62 trades, avg +1.9% · 2025: 40 trades, avg -0.3% · 2026: 26 trades, avg -2.3%

## Notes
- Nifty 50 here is the price index (no dividends, about 1.2%/yr less than the total-return index).
- The stock list is today's large/mid caps, which flatters any strategy using it (stocks that fell out are missing). 'Same stocks, held equally' has the same flaw, so compare the strategy mainly against that row.
- Costs 0.25% per side · capital ₹250,000 · up to 8 positions, equal size.