"""比賽正式策略：營收確認動能（rev_confirm）＋財報季排除濾網。回測與每日管線共用。

依據（backtest/TASK_seasonal.md、results/revexp_B.md）：
  - 營收 3v12 × 60 日動能雙重排序：營收強組內「股價領先」勝「股價落後」（全年 t −2.50 for 落後−領先）
  - 財報季窗口（3/4/7/10 月底起）rev_confirm 平均超額 +2.04%/24 日（t 3.25，54 窗）；比賽 10/26–11/27 涵蓋 Q3 財報期限
  - 「營收後 1/3 但動能前 1/3」比賽季 −2.73%（t −3.8）→ 排除
  - 檔數 5/8/12、台積電 15–21.4% 帶寬窄 → 取中間值 8 檔、20%（不是回測最佳點）

純函式：輸入 T−1（含）以前的資料表，輸出目標權重與每檔的事實（給 D-Plan 用）。
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

TSMC = "2330"


@dataclass(frozen=True)
class Params:
    tsmc_w: float = 0.0            # 10/14 晉級機率實驗（tail_eval.py）：台積 0%＋核心 10 檔進前 6 機率 14.5% vs 原 20%＋8 檔 10.8%
    k: int = 10                    # 核心檔數（10×9.5% 吃滿資金）
    core_cap: float = 0.095        # 單檔目標上限。1005 更新：規劃時（前收）≤10% 即合規，價格波動超限有 5 日寬限
                                   # → 原 8.33%（防加碼當日超限）放寬；rules1005_eval：月度窗 +1.13% vs +1.08%、比賽季 +1.62% vs +1.45%
    invest: float = 0.97           # 目標投入（其餘現金；首日壓力現金會再多留）
    n_hold: int = 22               # 目標檔數（留 2 檔緩衝，1 筆不成交不會跌破 20）
    rebalance_days: tuple = (1, 11)       # 第幾個比賽日重算目標：開賽（10/27）、10 月營收期限（11/10）。10/18 晉級機率：1/11 勝 1/11/21
    rev_top: float = 2 / 3         # 營收前 1/3
    mom_min: float = 0.5           # 動能過半
    excl_rev: float = 1 / 3        # 排除：營收後 1/3
    excl_mom: float = 2 / 3        #       且動能前 1/3


def factor_table(universe: list[str], close: pd.DataFrame, rev: pd.DataFrame, asof) -> pd.DataFrame:
    """T−1 可得的因子。rev 索引＝月營收公布期限日（FinLab monthly_revenue 慣例），<= asof 即已公布。"""
    c = close.reindex(columns=universe).loc[:asof].ffill()
    r = rev.reindex(columns=universe).loc[:asof]
    rev3v12 = r.iloc[-3:].mean() / r.iloc[-12:].mean()
    mom60 = c.iloc[-1] / c.iloc[-61] - 1
    t = pd.DataFrame({"rev3v12": rev3v12, "mom60": mom60, "close": c.iloc[-1],
                      "rev_month": r.index[-1]})
    t["rev_pct"] = t["rev3v12"].rank(pct=True)
    t["mom_pct"] = t["mom60"].rank(pct=True)
    return t


def classify(ft: pd.DataFrame, p: Params = Params()) -> pd.Series:
    """每檔標籤：confirm（營收強且股價確認）、excluded（營收弱但股價領先）、other。"""
    lab = pd.Series("other", index=ft.index)
    lab[(ft.rev_pct >= p.rev_top) & (ft.mom_pct >= p.mom_min)] = "confirm"
    lab[(ft.rev_pct <= p.excl_rev) & (ft.mom_pct >= p.excl_mom)] = "excluded"
    return lab


def target_weights(ft: pd.DataFrame, tradable: set[str], held: set[str], blocked: set[str],
                   cheapest: list[str], p: Params = Params(), avoid: set[str] = frozenset()
                   ) -> tuple[dict[str, float], dict[str, str]]:
    """回傳 (目標權重, 每檔角色)。角色：core / fill / stub / tsmc。

    tradable 近 5 日都有成交；blocked 當日股數變動（未持有者不建倉）；cheapest 依每張價格由低到高。
    avoid：未來 5 個交易日內有現金增資除權（比賽無法認購）→ 不買、已持有就出清。
    """
    lab = classify(ft, p)
    ok = {c for c in tradable if lab.get(c) != "excluded" and c not in avoid and (c not in blocked or c in held)}
    cand = ft[(lab == "confirm") & ft.index.isin(ok)].sort_values("rev3v12", ascending=False).index.tolist()
    rest = ft[ft.index.isin(ok) & ~ft.index.isin(cand)].sort_values("rev3v12", ascending=False).index.tolist()
    order = [c for c in cand + rest if c != TSMC]

    w, role = ({TSMC: p.tsmc_w}, {TSMC: "tsmc"}) if p.tsmc_w > 0 else ({}, {})
    room = p.invest - p.tsmc_w
    each = min(p.core_cap, room / p.k)
    for c in order[: p.k]:
        w[c], role[c] = each, "core"
    left = room - each * p.k
    n_fill = max(0, p.n_hold - len(w))
    if left > 0.01 and n_fill:
        per = min(p.core_cap, left / n_fill)
        for c in order[p.k: p.k + n_fill]:
            w[c], role[c] = per, "fill"
    for c in [c for c in cheapest if c in ok and c not in w][: max(0, p.n_hold - len(w))]:
        w[c], role[c] = 1e-6, "stub"       # 湊檔數：1 張
    return w, role


# ---------------- comp4（10/07 討論後的升級候選）----------------
def comp4_table(ft: pd.DataFrame, close: pd.DataFrame, core5: pd.Series, asof) -> pd.DataFrame:
    """四因子等權：營收 3v12、60 日動能、貼近 252 日高點、V6 core5（factors_live.core5_score）的股池百分位平均。

    依據 backtest/results/exp_1007_*.md：月度 152 窗 財報季 +2.42%/24 日（t 3.12）、近 3 年 +1.27%；
    長跑 2015~ CAGR 30.7%／Sharpe 1.42（vs 0050 21.6%／1.12）。IC 動態加權反而較差 → 固定等權。
    回傳的表可直接丟給 target_weights：rev3v12 欄換成合成分數（排序鍵），confirm＝前 1/3，排除＝後 1/3。
    """
    c = close.reindex(columns=ft.index).loc[:asof].ffill()
    near = (c.iloc[-1] / c.iloc[-252:].max()).rank(pct=True)
    score = pd.concat([ft.rev_pct, ft.mom_pct, near, core5.reindex(ft.index)], axis=1).mean(axis=1)
    t = ft.copy()
    t["near_pct"] = near
    t["core5"] = core5.reindex(ft.index)
    t["score"] = score
    t["rev3v12_raw"] = ft["rev3v12"]
    t["rev3v12"] = score
    t["rev_pct"] = score.rank(pct=True)
    t["mom_pct"] = 1.0
    return t
