"""每日 D-Plan 管線空跑（SPEC §4.4 驗收 1）：拿歷史比賽季逐日產 D-Plan → 本地驗證 → 獨立記帳對引擎 NAV。

用法：python -X utf8 dryrun_dplan.py [--start 2025-10-27] [--team TEAM_DRY]
輸出：dryrun/<start>/D-Plan_*.json、dryrun/<start>/report.md
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

import data
import engine
import strategies as S

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import dplan  # noqa: E402
import ledger  # noqa: E402
import strategy as SP  # noqa: E402
from verify_dplan_local import verify  # noqa: E402

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-10-27")
    ap.add_argument("--team", default="TEAM_DRY")
    ap.add_argument("--strategy", default="comp4", choices=["comp4", "rev_confirm"])
    a = ap.parse_args()
    m = data.load()
    uni = [c for c in data.pit_universe(m, a.start) if c in m.close]
    names = pd.read_csv(ROOT.parent / "data" / "universe_150.csv", dtype=str).set_index("code")["name"].to_dict()
    out = ROOT / "dryrun" / (a.start if a.strategy == "rev_confirm" else f"{a.start}_{a.strategy}")
    out.mkdir(parents=True, exist_ok=True)
    c0050 = m.close["0050"].ffill()
    from seasonal import load_extra
    rev = load_extra()["rev"]

    st = ledger.initial(a.start)
    rows, problems = [], []

    def hook(h):
        nonlocal st
        T = h["T"]
        i = m.days.get_loc(T)
        prev = m.days[i - 1]
        strat = h["strategy"]
        ft = S.Comp4Live.comp4_ft(m, h["universe"], prev) if a.strategy == "comp4" else SP.factor_table(h["universe"], m.close, rev, prev)
        role = strat.last_role or {}
        c = c0050.iloc[: i]
        market = dict(c0050=float(c.iloc[-1]), r20=float(c.iloc[-1] / c.iloc[-21] - 1),
                      vs_ma60=float(c.iloc[-1] / c.iloc[-60:].mean() - 1),
                      breadth=float(ft["mom60"].median()))
        rev_asof = rev.loc[:prev].index[-1].strftime("%Y-%m-%d")
        started = datetime.combine(prev.date(), datetime.min.time()) + timedelta(hours=19, minutes=45)
        # 管線用「自己的帳」：前日淨值、持股、現金都來自 ledger，不偷看引擎
        shares_l, cash_l, nav_l = dict(st["shares"]), st["cash"], st["nav"]
        for ev in h["events"]:            # T 日公司行動先套到持股（與引擎同口徑；配股延後者股數不變）
            sid, mult = ev[0], ev[1]
            if shares_l.get(sid, 0) > 0 and not (len(ev) > 3 and ev[3] in ledger.STOCK_DIV and mult > 1):
                shares_l[sid] *= mult
        doc = dplan.build(a.team, T.strftime("%Y-%m-%d"), shares_l, nav_l, cash_l, h["pc_raw"], h["decisions"],
                          ft, role, market, prev.strftime("%Y-%m-%d"), rev_asof, started,
                          started + timedelta(minutes=8), names)
        p = dplan.save(doc, out)
        errs = verify(doc, shares_l, nav_l, h["pc_raw"], cash_l, set(h["universe"]), p)
        got = {o["ticker"]: (o["shares"] // 1000) * (1 if o["side"] == "BUY" else -1) for o in doc["orders"]}
        if got != h["orders"]:
            errs.append(f"D-Plan 委託與引擎委託不同：{ {k: (got.get(k), h['orders'].get(k)) for k in set(got) | set(h['orders']) if got.get(k) != h['orders'].get(k)} }")
        st, notes = ledger.apply_day(st, T.strftime("%Y-%m-%d"), got, h["vwap"], h["close"], h["events"])
        rows.append(dict(date=T.date(), day=h["day_no"], n_orders=len(doc["orders"]), n_dec=len(doc["decisions"]),
                         n_nt=len(doc["no_trade_decisions"]), intent=doc["market_view"]["posture"]["net_exposure_intent"],
                         regime=doc["market_view"]["regime"], errors=len(errs), ledger_nav=st["nav"]))
        problems.extend(f"{T.date()} {e}" for e in errs)

    r = engine.run(m, S.ALL[a.strategy](), a.start, 24, universe=uni, hook=hook)
    df = pd.DataFrame(rows)
    df["engine_nav"] = r.daily["nav"].values
    df["diff"] = df["ledger_nav"] - df["engine_nav"]
    L = [f"# D-Plan 空跑 {a.start}（24 交易日，策略 {a.strategy}）", "",
         f"引擎：報酬 {r.ret:+.2%}、警告 {r.warnings}；D-Plan 驗證錯誤 {len(problems)} 筆；"
         f"記帳 vs 引擎 NAV 最大差 {df['diff'].abs().max():,.2f} 元", "",
         "| 日期 | 第幾日 | 委託 | decisions | no_trade | 姿態 | regime | 驗證錯誤 | 記帳 NAV（億）| 差（元）|",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for x in df.itertuples():
        L.append(f"| {x.date} | {x.day} | {x.n_orders} | {x.n_dec} | {x.n_nt} | {x.intent} | {x.regime} | {x.errors} | "
                 f"{x.ledger_nav / 1e8:.4f} | {x.diff:,.2f} |")
    if problems:
        L += ["", "## 驗證錯誤", ""] + [f"- {p}" for p in problems[:50]]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:4]))
    if problems:
        print("\n".join(problems[:20]))


if __name__ == "__main__":
    main()
