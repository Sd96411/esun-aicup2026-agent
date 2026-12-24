"""選擇過程的 walk-forward：每年年初只用「之前」的窗口挑出 P(前6) 最高的設定，拿去跑當年；與事後選定的定版比較。

輸入：results/tail_windows_phase7a.csv（每個變體 × 每個 24 日窗的 P(前6)、超額）
做法：
  擴張視窗（anchored）：用 2013～Y−1 全部窗口選；滾動視窗（rolling）：只用最近 5 年選
  每年 Y 的樣本外成績＝被選中設定在 Y 年窗口（月度窗＋當年比賽季）的平均 P(前6)、超額
比較對象：定版（五因子｜台積0%｜核心10｜1、11日）在同年的成績；以及每年「事後最佳」（上限）
用法：python -X utf8 wf_selection.py → results/wf_selection.md
"""
from pathlib import Path

import numpy as np
import pandas as pd

B = Path(__file__).resolve().parent
R = B / "results"
FINAL = "五因子｜台積0%｜核心10｜1、11日"
PC = "p_120_0.4_0.015"


def main():
    W = pd.read_csv(R / "tail_windows_phase7a.csv", parse_dates=["start"])
    W["y"] = W.start.dt.year
    years = sorted(W.y.unique())
    rows = []
    for mode, look in (("擴張", None), ("滾動5年", 5)):
        for Y in years[3:]:                        # 至少 3 年歷史才開始選
            hist = W[(W.y < Y) & (~W.comp)]
            if look:
                hist = hist[hist.y >= Y - look]
            pick = hist.groupby("v")[PC].mean().idxmax()
            cur = W[W.y == Y]
            g = cur.groupby("v")[[PC, "ex"]].mean()
            rows.append(dict(mode=mode, year=Y, pick=pick, p_pick=g.loc[pick, PC], ex_pick=g.loc[pick, "ex"],
                             p_final=g.loc[FINAL, PC] if FINAL in g.index else np.nan,
                             ex_final=g.loc[FINAL, "ex"] if FINAL in g.index else np.nan,
                             p_best=g[PC].max(), best=g[PC].idxmax()))
    D = pd.DataFrame(rows)
    L = ["# 選擇過程 walk-forward（每年只用過去窗口挑設定）", "",
         "| 方式 | 樣本外年數 | WF 選出的 P(前6) | 定版同期 P(前6) | 每年事後最佳（上限） | WF 選出的超額 | 定版超額 | WF 選到定版的年數 |",
         "|---|---|---|---|---|---|---|---|"]
    for mode, g in D.groupby("mode", sort=False):
        L.append(f"| {mode} | {len(g)} | {g.p_pick.mean():.1%} | {g.p_final.mean():.1%} | {g.p_best.mean():.1%} | "
                 f"{g.ex_pick.mean():+.2%} | {g.ex_final.mean():+.2%} | {(g.pick == FINAL).sum()} |")
    L += ["", "## 逐年（擴張視窗）", "", "| 年 | WF 選出 | P(前6) | 定版 P(前6) |", "|---|---|---|---|"]
    for r in D[D["mode"] == "擴張"].itertuples():
        L.append(f"| {r.year} | {r.pick} | {r.p_pick:.1%} | {r.p_final:.1%} |")
    L += ["", "判讀：WF 選出的平均 P(前6) 接近定版 → 選擇偏誤小；明顯低於定版 → 定版的回測成績有事後挑選的灌水，真實期望應往 WF 數字打折。"]
    (R / "wf_selection.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
