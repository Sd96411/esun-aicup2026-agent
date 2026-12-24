"""長期連續回測：策略在比賽規則下從 START 一路跑到資料最後一天，與 0050 比權益曲線、Sharpe、NAV。

和 windows.py 的差別：
  - 一條連續曲線（不是 24 日視窗分布），股池每季 PIT 重建（roll_universe）
  - 股息除息日入現金（div_to_cash；比賽註1 的「期末加回」放到 10 年會讓股息閒置失真）
  - 0050：首日 VWAP 買進（含手續費）、股息於除息日以收盤價再投入（總報酬）、分割照調
  - 配股零股以參考價折現金（odd_to_cash；否則殘部位累積讓檔數 >30）
  - Active Share 不檢查（2026 的主動 ETF 持股套到 2015 年沒有意義）
用法：python -X utf8 longrun.py [--start 2015-01-05]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import data
import engine
import strategies as S
from rules import FEE, INIT_CASH

OUT = Path(__file__).resolve().parent / "results"


def bench_0050(m: data.Market, i0: int, i1: int) -> pd.Series:
    days = m.days
    c = m.close["0050"].ffill()
    ev = m.events[(m.events["sid"] == "0050") & (m.events["date"] > days[i0]) & (m.events["date"] <= days[i1])]
    ev = {r.date: r for r in ev.itertuples()}
    sh = INIT_CASH / (m.vwap["0050"].iloc[i0] * (1 + FEE))
    out = []
    for i in range(i0, i1 + 1):
        r = ev.get(days[i])
        if r is not None:
            sh *= r.mult
            sh *= 1 + r.cash / c.iloc[i]          # 股息以除息日收盤再投入
        out.append(sh * c.iloc[i])
    return pd.Series(out, index=days[i0:i1 + 1], name="0050")


def metrics(nav: pd.Series) -> dict:
    r = nav.pct_change().dropna()
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    dd = nav / nav.cummax() - 1
    cagr = (nav.iloc[-1] / INIT_CASH) ** (1 / yrs) - 1
    return dict(final_nav=float(nav.iloc[-1]), total=float(nav.iloc[-1] / INIT_CASH - 1), cagr=float(cagr),
                vol=float(r.std() * np.sqrt(252)), sharpe=float(r.mean() / r.std() * np.sqrt(252)),
                mdd=float(dd.min()), calmar=float(cagr / -dd.min()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2015-01-05")
    ap.add_argument("--strategies", default=",".join(S.ALL))
    a = ap.parse_args()
    m = data.load()
    days = m.days
    i0 = int(days.searchsorted(pd.Timestamp(a.start)))
    n = len(days) - i0
    navs, info = {}, {}
    for nm in a.strategies.split(","):
        t = time.time()
        if nm in ("rev_confirm", "comp4"):     # 長跑：比賽日 1/11/21 的節奏延伸為每 10 個交易日
            import strategy as SP
            strat = S.ALL[nm](SP.Params(rebalance_days=tuple(range(1, n + 1, 10))))
        else:
            strat = S.ALL[nm]()
        r = engine.run(m, strat, days[i0], n_days=n, check_as=False, roll_universe=True,
                       div_to_cash=True, odd_to_cash=True)
        d = r.daily
        navs[nm] = d["nav"]
        info[nm] = dict(warnings=r.warnings, cost_total=float((d["cost"] / d["nav"]).sum() / (n / 252)),
                        turnover_yr=float(d["turnover"].sum() / (n / 252)), cash_avg=float(d["cash_ratio"].mean()),
                        errors=r.strategy_errors)
        print(f"{nm}: {time.time() - t:.0f}s warnings={r.warnings} errors={r.strategy_errors}", flush=True)
        if r.warnings:
            print("  ", [l for l in r.log if "警告" in l][:5])
    navs["0050"] = bench_0050(m, i0, len(days) - 1)
    nav = pd.DataFrame(navs)
    nav.to_csv(OUT / "longrun_nav.csv", encoding="utf-8-sig")

    rows = []
    for c in nav:
        mt = metrics(nav[c])
        mt.update(info.get(c, {}))
        rows.append(dict(name=c, **mt))
    tab = pd.DataFrame(rows).set_index("name")
    yearly = nav.resample("YE").last()
    yearly = pd.concat([nav.iloc[[0]], yearly]).pct_change().dropna()
    yearly.index = yearly.index.year
    # 第一年用首日 NAV 當基期
    first = nav.index[0].year
    yearly.loc[first] = nav[nav.index.year == first].iloc[-1] / INIT_CASH - 1

    L = [f"# 長期連續回測（{nav.index[0].date()} ~ {nav.index[-1].date()}，本金 10 億）", "",
         "比賽規則全套（官方下單公式、VWAP 成交、20–30 檔、單檔上限、現金 <25%、警告作廢），"
         "股池每季 PIT 重建；股息除息日入現金；0050＝總報酬（股息再投入）。", "",
         "| | 期末 NAV（億）| 總報酬 | CAGR | 年化波動 | Sharpe | MDD | Calmar | 警告 | 年換手 | 年成本拖累 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in tab.iterrows():
        L.append(f"| {k} | {r.final_nav / 1e8:,.2f} | {r.total:+.1%} | {r.cagr:+.1%} | {r.vol:.1%} | {r.sharpe:.2f} | "
                 f"{r.mdd:.1%} | {r.calmar:.2f} | {'' if pd.isna(r.get('warnings')) else int(r.warnings)} | "
                 f"{'' if pd.isna(r.get('turnover_yr')) else f'{r.turnover_yr:.1f}x'} | "
                 f"{'' if pd.isna(r.get('cost_total')) else f'{r.cost_total:.1%}'} |")
    L += ["", "## 逐年報酬", "", "| 年 | " + " | ".join(nav.columns) + " |", "|---" * (len(nav.columns) + 1) + "|"]
    for y, r in yearly.iterrows():
        L.append(f"| {y} | " + " | ".join(f"{v:+.1%}" for v in r) + " |")
    txt = "\n".join(L)
    (OUT / "longrun_summary.md").write_text(txt, encoding="utf-8")
    (OUT / "longrun_metrics.json").write_text(json.dumps({"metrics": tab.reset_index().to_dict("records"),
                                                          "yearly": {int(y): r.to_dict() for y, r in yearly.iterrows()}},
                                                         ensure_ascii=False, default=float), encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
