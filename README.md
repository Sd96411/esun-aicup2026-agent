# Agent Fund Manager — E.SUN AI CUP 2026 (Taiwan equities)

An autonomous, rule-based "AI fund manager" built for the **E.SUN AI CUP 2026 — Agent Fund Manager** competition
(student division, team of two). Every trading night it ingests the organizer's DataPack, scores a 150-stock universe,
converts target weights into board-lot orders under the competition's risk rules, writes a fully cited decision report
(the *D-Plan* JSON), validates it against the official schema plus a local rule checker, and delivers it over Telegram —
with zero manual edits.

> **Result (preliminary round, 2026-10-27 → 11-27, 24 trading days):** −18.01%, rank 146 / 346 in the student division
> (top 6 advance) — did not advance. The market fell −14.6% over the same window. Stock selection beat its own universe
> and the benchmark active ETF; the gap to the index came from two structural choices (fully invested, 0% TSMC).
> Full post-mortem below and in [`docs/zh-TW/POSTMORTEM.md`](docs/zh-TW/POSTMORTEM.md).

**What this repo shows**

- A **competition-rule replica backtester** shared 1:1 with the live pipeline (same order math, same settlement and
  violation logic), so backtests and live orders cannot drift apart.
- A **research protocol**: rolling 24-day windows, a random-compliant-opponent field for rank percentiles, a
  two-period acceptance rule (must win both 2013–22 and 2023+), and a tournament simulation that optimises
  *P(top-6)* rather than mean excess return.
- A **production-grade nightly pipeline**: dual-source data cross-checks, ledger reconciliation against the official
  DataPack, schema + rule validation gates, content-hashed `code_version` with archived code per version, self-healing
  for failed/voided trades, Telegram delivery. **24 / 24 daily plans delivered.**
- An **honest post-mortem** that separates real lessons from hindsight.

---

## 1. Architecture

```mermaid
flowchart LR
    DP[Official DataPack<br/>holdings · cash · NAV] -->|Telegram| BOT[tg_dplan_bot.py<br/>receive & schedule]
    subgraph Nightly["Nightly run (Windows Task Scheduler, 21:00 / 22:30 retry)"]
        BOT --> LR[live_run.py]
        LR --> F[1 Fetch<br/>FinLab · TWSE/TPEx · MOPS]
        F --> R[2 Reconcile<br/>DataPack vs own ledger]
        R --> X[3 Cross-check<br/>close: 2 sources<br/>revenue: 3 sources]
        X --> D[4 Decide<br/>Comp4Live: score → targets<br/>or maintain]
        D --> O[5 Orders<br/>risk engine → official lot formula]
        O --> P[6 Report<br/>D-Plan v4.3: facts → inferences → decisions → orders]
        P --> V{7 Validate<br/>official JSON schema<br/>+ local checker}
        V -->|fail| REJ["*_REJECTED.json<br/>not delivered"]
        V -->|pass| A[8 Archive<br/>sha256 code_version + zip]
    end
    A -->|D-Plan JSON + summary| TG[Telegram group] --> UP[Teammate uploads unchanged<br/>before 08:55]
```

| Module | Responsibility |
|---|---|
| `src/strategy.py`, `src/factors_live.py` | Parameters, factor table, target weights |
| `src/revenue.py` | Point-in-time monthly-revenue availability (MOPS snapshot > TEJ release date > statutory deadline) |
| `src/orders.py` | Target weights → board lots (stress-tested cash, post-trade weight cap, turnover band, cash refill) |
| `src/rules.py` | Official rule constants, official order formula, settlement & violation judgement |
| `src/dplan.py`, `src/verify_dplan_local.py` | D-Plan generation (templated text + citation chain) and the local validator |
| `src/datapack.py`, `src/ledger.py`, `src/crosscheck.py` | DataPack parsing, own ledger, dual-source data checks |
| `backtest/engine.py` | Day-by-day competition simulator: T−1 decision → official orders → T VWAP fill → T close settlement |
| `backtest/strategies.py` | Strategy plug-ins (`Comp4Live` is the production strategy) |
| `backtest/live_run.py`, `backtest/tg_dplan_bot.py` | Nightly entry point, Telegram I/O |

**Agent autonomy.** No human picks stocks or share counts. The two manual steps are forwarding the DataPack and uploading
the generated JSON unchanged. The daily decision path uses no LLM: decisions are rules + risk engine, and report text is
program-filled templates, so every number in the report traces back to data.

## 2. Strategy: revenue-confirmed momentum ("comp4")

Score each of the 150 official stocks on five equal-weighted cross-sectional percentiles, all point-in-time
(only data public by T−1 close):

| # | Factor | Definition |
|---|---|---|
| 1 | Revenue momentum | 3-month avg revenue ÷ 12-month avg (by actual release date) |
| 2 | Revenue YoY | Latest month YoY growth |
| 3 | Price momentum | 60-day return |
| 4 | Near 52-week high | Close ÷ 252-day max close |
| 5 | core5 composite | Revenue at high, revenue 3v12, foreign ownership, shareholder-count change (−), short/margin ratio (−) |

**Construction:** top 10 at ~9.5% each, ranks 11–22 fill the rest (rules require 20–30 holdings), bottom third excluded,
TSMC deliberately 0%. Re-target on competition days 1 and 11; other days only maintain (trim > 9.8%, refill cash > 6%,
self-heal missing core names). Names with upcoming cash-offering ex-dates are avoided.

**Risk engine (why orders never get voided after day 2):** a buy may never leave a holding > 10% even if that stock
limits up and everything else limits down (cap ≈ 8.33%); stressed cash (buys +10%, sells −10%) must stay ≥ 0; sells are
capped at DataPack inventory; 1% NAV turnover band. Lots are back-solved through the official formula
`floor(w × NAV / close / 1000) × 1000 − current`, so the plan and the platform's orders always match.

## 3. Research & backtest methodology

- **Same engine for research and production.** `engine.py` reuses `src/rules.py` and `src/orders.py`; unit tests check
  rule edges against hand-computed synthetic markets.
- **Evaluation unit = a 24-trading-day window**, like the competition: 152 monthly windows (2014–2026), 13 historical
  "competition seasons" (each Oct 26 + 24 days), 568 rolling windows.
- **Rank, not just return:** each window is scored against 1,000 random rule-compliant portfolios to get a percentile;
  `tail_eval.py` simulates a field of opponents to estimate **P(top 6)** directly.
- **Acceptance rule:** a change ships only if it wins in *both* 2013–22 and 2023+ (the latter overlaps factor selection,
  so it is treated as optimistic).
- **Alternatives tested and rejected under the same engine:** LightGBM ranking, LiMT variants, classifier, behavioural
  and agentic (LLM-mined factor) models, factor orthogonalisation — none beat the equal-weight rule set.
  (The review scripts are not included, because most of those models were written by others.)

| Backtest (same engine, vs 0050) | comp4 |
|---|---|
| 24-day windows, mean excess (152 windows) | **+0.94%** (t 1.84) |
| Earnings-season windows (Mar/Apr/Jul/Oct start) | **+3.13%** (t 3.11) |
| Competition seasons 2013–2025, mean excess | **+1.62%**, 4/13 seasons in opponent-field top 6% |
| 2023+ continuous: CAGR / Sharpe / MDD | 57.5% / 1.82 / −33.5% (0050: 51.1% / 1.89 / −27.5%) |
| Rule warnings across all backtests | 0 |
| Estimated **P(top 6)** (tournament sim) | **14.5%** (vs 10.8% with a 20% TSMC sleeve) |

Dropping the TSMC sleeve lowered expected excess (+1.13% → +0.94%) but widened the distribution, raising P(top 6) —
consistent across both periods and six opponent-field assumptions. That trade-off is the key decision the post-mortem
revisits.

## 4. Live result & post-mortem

| 10/22 close → 11/27 close | Return | Max drawdown |
|---|---|---|
| **Ours** | **−18.01%** | −26.9% |
| TAIEX total return | −14.62% | −23.4% |
| 0050 | −13.56% | −22.3% |
| TSMC | −8.60% | −17.5% |
| Universe, equal weight | −20.93% | −29.6% |
| Active ETF 00984A | −21.25% | −30.0% |

- **Selection worked on its own turf:** +2.9 pt vs the equal-weight universe, +3.2 pt vs the active ETF.
- **The index gap was TSMC 0% + fully invested.** Beta vs 0050 was 0.98 (not a high-beta book). The two worst relative
  days: a momentum crash (−3.7 pt, five core names limit-down) and a TSMC-led rebound (−3.1 pt).
- **Real lesson — objective mismatch.** We optimised long-horizon return; the contest rewards a 24-day rank among
  300+ teams. In a falling market the winners were those who *lost less* (cash, defensives, TSMC). P(top 6) had been
  estimated under normal markets only; a bear-market scenario was never evaluated separately.
- **Not a lesson — market timing.** Separate studies of index timing (61 features × rules / GBM / ridge / RL) failed
  walk-forward thresholds four times; "should have held cash" is hindsight from one 24-day sample.
- **Ops:** 24/24 plans delivered; one violation on day 2 (post-trade weight judged at the platform's close price)
  fixed the same night by the stressed post-trade cap — no recurrence.

Attribution script: [`postmortem/postmortem.py`](postmortem/postmortem.py).

## 5. Team and credits

Team of two. The strategy came out of joint discussion with my teammate, who also built a separate research
pipeline of their own (not part of this repository). Their ablation study on 10/18 proposed the fifth factor
(single-month revenue YoY); I re-validated it under this competition engine before adopting it (estimated P(top 6)
13.4% → 17.8%, better in both periods). This repository is my implementation: the competition engine, risk rules,
strategy code, nightly pipeline, validator and post-mortem.

## 6. Repository layout

```
src/              live decision code (strategy, orders, rules, D-Plan, validator, ledger, cross-check)
backtest/         competition engine, strategies, evaluation & research scripts, nightly runner, Telegram bot
backtest/tests/   unit tests (engine rule edges, D-Plan validator)
postmortem/       post-competition attribution
ops/              Windows Task Scheduler scripts
docs/zh-TW/       original competition README, strategy spec, post-mortem (Traditional Chinese)
docs/dplan_templates/  example D-Plans (dry-run accounts)
```

## 7. Running it

```bash
pip install -r requirements_live.txt
cp .env.example .env               # FinLab token, Telegram bot (optional)
cd backtest
python -X utf8 -m unittest discover -s tests       # 14 pass; 9 validator tests need a dry-run D-Plan first
python -X utf8 dryrun_dplan.py --start 2025-10-27 --strategy comp4
python -X utf8 comp_season.py                      # 13 competition seasons
python -X utf8 final_eval.py comp4                 # 152 monthly windows
python -X utf8 tail_eval.py                        # P(top 6) tournament simulation
```

**Data is not included.** Market data comes from FinLab (paid licence; cached on first run), official closes from
TWSE/TPEx, revenue snapshots from MOPS. The organizer's DataPacks, the official 150-stock list (`data/universe_150.csv`),
live D-Plans, the official JSON schema and other competition documents are not redistributed. Without the schema,
the validator runs only its local rule checks.

Python 3.11 · pandas · numpy · requests · finlab · jsonschema · python-dotenv
