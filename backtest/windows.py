"""Rolling 24 日視窗批次：錦標賽視角評估策略。

用法：
  python -X utf8 windows.py                      # 全部策略、2015 起、每 5 個交易日一個視窗
  python -X utf8 windows.py --strategies laggard --step 10 --since 2020-01-01
  python -X utf8 windows.py --calibrate          # 只跑漂移緩衝校準

每個視窗輸出：策略報酬／MDD／警告／AS、0050 報酬、股池等權報酬、
「隨機合規對手場」(300 組) 的百分位。視窗高度重疊，不是獨立樣本——看分布形狀，別看 t 值。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import data
import engine
import strategies as S
from rules import FEE, TSMC

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
N_DAYS = 24


def growth(m: data.Market, sids, i0: int, i1: int) -> pd.Series:
    """第 i0 日 VWAP 買進、持有到 i1 收盤（含公司行動、股息期末加回）的每元價值倍數。"""
    days = m.days
    ev = m.events[(m.events["date"] > days[i0]) & (m.events["date"] <= days[i1]) & m.events["sid"].isin(sids)]
    close_ff = m.close[sids].iloc[: i1 + 1].ffill()
    px1 = m.vwap[sids].iloc[i0].fillna(close_ff.iloc[i0 - 1])
    mult = pd.Series(1.0, index=sids)
    div = pd.Series(0.0, index=sids)
    for r in ev.itertuples():
        if r.kind == "tse_spo":          # 與引擎 spo_no_comp 同口徑：現增除權不配股
            continue
        div[r.sid] += mult[r.sid] * r.cash
        mult[r.sid] *= r.mult
    return (close_ff.iloc[i1] * mult + div) / px1 / (1 + FEE)


def random_field(g: pd.Series, rng: np.random.Generator, n: int = 300) -> np.ndarray:
    """無技能對手：20–30 檔、2330 權重 U(5%,25%)、其餘 Dirichlet 封頂 10%、現金 U(2%,10%)，買進持有。"""
    g = g.dropna()
    others = [c for c in g.index if c != TSMC]
    out = np.empty(n)
    for j in range(n):
        k = rng.integers(19, 30)
        pick = rng.choice(others, size=k, replace=False)
        cash = rng.uniform(0.02, 0.10)
        tw = rng.uniform(0.05, 0.25) if TSMC in g.index else 0.0
        w = rng.dirichlet(np.ones(k)) * (1 - cash - tw)
        for _ in range(10):
            ex = np.clip(w - 0.10, 0, None).sum()
            w = np.minimum(w, 0.10)
            free = w < 0.10
            if ex < 1e-9 or not free.any():
                break
            w[free] += ex * w[free] / w[free].sum()
        out[j] = cash + tw * g.get(TSMC, 1.0) + float(w @ g[pick].values) - 1
    return out


def run_windows(names, since="2015-01-01", step=5, seed=0, universe="pit"):
    m = data.load()
    days = m.days
    starts = [i for i in range(int(days.searchsorted(pd.Timestamp(since))), len(days) - N_DAYS + 1, step)]
    rng = np.random.default_rng(seed)
    rows = []
    t0 = time.time()
    for n_done, i0 in enumerate(starts):
        T0 = days[i0]
        i1 = i0 + N_DAYS - 1
        uni = data.pit_universe(m, T0) if universe == "pit" else             [c for c in data.official_universe() if m.close[c].iloc[i0 - 1:i1 + 1].notna().any()]
        g = growth(m, uni, i0, i1)
        field = random_field(g, rng)
        b0050 = float(growth(m, ["0050"], i0, i1).iloc[0] - 1) if "0050" in m.close else np.nan
        base = dict(start=T0, end=days[i1], ret_0050=b0050, ret_ew=float(g.mean() - 1),
                    field_p50=float(np.median(field)), field_p94=float(np.quantile(field, 0.94)))
        for nm in names:
            r = engine.run(m, S.ALL[nm](), T0, N_DAYS, universe=uni)
            d = r.daily
            rows.append(dict(base, strategy=nm, ret=r.ret, mdd=r.mdd, warnings=r.warnings,
                             dq=r.disqualified or "", as_breach=r.as_breach or "",
                             as_min=float(d["as_min"].min()), cash_day1=float(d["cash_ratio"].iloc[0]),
                             cash_avg=float(d["cash_ratio"].mean()), cost=float(d["cost"].sum() / 1e9),
                             max_w=float(d["max_w"].max()), pctile=float((field < r.ret).mean()),
                             pre_issue_days=int((d["pre_issues"] != "").sum()),
                             strategy_errors=r.strategy_errors))
        if n_done % 50 == 0:
            print(f"[{n_done + 1}/{len(starts)}] {T0.date()}  {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"windows_{universe}.csv", index=False, encoding="utf-8-sig")
    return df


def summarize(df: pd.DataFrame) -> str:
    def block(sub: pd.DataFrame, title: str) -> list[str]:
        L = [f"### {title}（{sub['start'].nunique()} 個視窗）", "",
             "| 策略 | 報酬中位 | p10 | p90 | 勝0050率 | 超額中位 | 對手場百分位中位 | P(≥94百分位) | MDD中位 | 有警告視窗 | AS破線視窗 | 首日現金 | 成本 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for nm, g in sub.groupby("strategy"):
            ex = g["ret"] - g["ret_0050"]
            L.append(f"| {nm} | {g.ret.median():+.2%} | {g.ret.quantile(.1):+.2%} | {g.ret.quantile(.9):+.2%} | "
                     f"{(ex > 0).mean():.0%} | {ex.median():+.2%} | {g.pctile.median():.0%} | {(g.pctile >= .94).mean():.0%} | "
                     f"{g.mdd.median():.1%} | {(g.warnings > 0).sum()} | {(g.as_breach != '').sum()} | "
                     f"{g.cash_day1.median():.1%} | {g.cost.median():.2%} |")
        b = sub.drop_duplicates("start")
        errs = int(sub["strategy_errors"].sum()) if "strategy_errors" in sub else 0
        L += ["", f"策略例外（被降級成零交易）總次數：{errs}", f"基準：0050 報酬中位 {b.ret_0050.median():+.2%}、股池等權 {b.ret_ew.median():+.2%}、"
                  f"對手場中位數 {b.field_p50.median():+.2%}、對手場第 94 百分位 {b.field_p94.median():+.2%}", ""]
        return L

    df = df.copy()
    df["start"] = pd.to_datetime(df["start"])
    L = ["# 初賽機制回測：rolling 24 日視窗", "",
         f"產生：{pd.Timestamp.now():%Y-%m-%d %H:%M}；視窗 {df.start.min().date()} ~ {df.start.max().date()}", ""]
    L += block(df, "全部視窗")
    L += block(df[df.start.dt.month.isin([10, 11])], "同季節（10–11 月開賽）")
    L += block(df[df.start >= "2023-01-01"], "近期（2023 起，AI 行情）")
    return "\n".join(L)


def calibrate():
    """漂移緩衝校準：下單時（T−1 收盤）到成交（T VWAP）、到結算（T 收盤）的價格偏離分布。"""
    m = data.load()
    days = m.days
    rows = []
    for i0 in range(int(days.searchsorted(pd.Timestamp("2015-01-01"))), len(days) - 1, 21):
        uni = data.pit_universe(m, days[i0])
        sl = slice(i0, min(i0 + 21, len(days)))
        pc = m.close[uni].ffill().shift(1).iloc[sl]
        rows.append(pd.DataFrame({"vwap_dev": (m.vwap[uni].iloc[sl] / pc - 1).stack(),
                                  "close_dev": (m.close[uni].iloc[sl] / pc - 1).stack()}))
    x = pd.concat(rows).dropna()
    q = [0.5, 0.9, 0.99, 0.999, 0.9999]
    L = ["## 漂移緩衝校準（2015 起、PIT 股池、單檔單日）", "",
         "| 分位 | VWAP/前收−1 | 收盤/前收−1 |", "|---|---|---|"]
    for qq in q:
        L.append(f"| {qq:.2%} | {x.vwap_dev.quantile(qq):+.2%} | {x.close_dev.quantile(qq):+.2%} |")
    # 組合層級：21 檔等權籃子的 VWAP 偏離（買單平均成交價 vs 前收）
    port = x.groupby(level=0)["vwap_dev"].mean()
    L += ["", f"股池等權籃子 VWAP 偏離：p99.9 = {port.quantile(.999):+.2%}，最大 = {port.max():+.2%}（n={len(port)} 日）",
          f"→ SPEC 用單檔 ±10% 壓力估現金，等於首日閒置約 {1 - 1 / 1.1:.1%} 現金；"
          f"若改用籃子 p99.9（{port.quantile(.999):+.2%}）＋1% 緩衝，可多投入約 "
          f"{(1 / (1 + port.quantile(.999) + .01) - 1 / 1.1):.1%}",
          "（⚠ 但籃子最大值曾達 " f"{port.max():+.2%}" "：首日放寬＝賭死亡螺旋，首日維持 ±10%；第 2 天起現金已知、閒置現金隔天補進即可，實際拖累只有 1 天）"]
    L += ["", "單檔 9% → 10%：需相對組合上漲 11.1%；台股單日 ±10% 限制下需該檔漲停＋組合跌 1% 以上，"
          "且註3 有 5 日寬限 → SAFE 9% 對漂移已足夠，風險主要在『加碼當日』（VWAP 成交後收盤再漲）。"]
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", default=",".join(S.ALL))
    ap.add_argument("--since", default="2015-01-01")
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--universe", choices=["pit", "official"], default="pit",
                    help="pit=歷史當時市值重建（無前視）；official=官方 2026 名單套用到所有視窗（有存活偏差，只當對照）")
    a = ap.parse_args()
    if a.calibrate:
        txt = calibrate()
    else:
        df = run_windows(a.strategies.split(","), a.since, a.step, universe=a.universe)
        txt = summarize(df) + "\n\n" + calibrate()
    (OUT / ("summary_calibrate.md" if a.calibrate else f"summary_{a.universe}.md")).write_text(txt, encoding="utf-8")
    print(txt)
