"""正式策略 rev_confirm 的月度視窗評估（152 窗，含財報季拆分）。比賽季 13 年見 comp_season.py、長跑見 longrun.py。
用法：python -X utf8 final_eval.py → results/final_month.csv、results/final_month.md
"""
import sys

import numpy as np
import pandas as pd

import data
import engine
import strategies as S
from seasonal import N, tstat, window_starts
from windows import growth, random_field

STRAT = sys.argv[1] if len(sys.argv) > 1 else "rev_confirm"
m = data.load()
d = m.days
rng = np.random.default_rng(0)
rows = []
for i0 in window_starts(d, False):
    uni = [c for c in data.pit_universe(m, d[i0]) if c in m.close]
    g = growth(m, uni, i0, i0 + N - 1)
    field = random_field(g, rng, 500)
    b = float(growth(m, ["0050"], i0, i0 + N - 1).iloc[0] - 1)
    r = engine.run(m, S.ALL[STRAT](), d[i0], N, universe=uni, check_as=False)
    rows.append(dict(start=d[i0], ret=r.ret, r0050=b, pct=float((field < r.ret).mean()), warn=r.warnings,
                     err=r.strategy_errors))
df = pd.DataFrame(rows)
df["ex"] = df.ret - df.r0050
df["season"] = np.where(df.start.dt.month.isin([3, 4, 7, 10]), "財報季", "其他月")
df.to_csv(f"results/final_month{'' if STRAT == 'rev_confirm' else '_' + STRAT}.csv", index=False, encoding="utf-8-sig")
L = [f"# {STRAT} 月度視窗（2014-01 ~ 2026-08，152 窗）", "",
     f"警告 {int(df.warn.sum())}、策略例外 {int(df.err.sum())}", "",
     "| 分組 | 視窗 | 平均報酬 | 平均超額 vs 0050 | t | 贏 0050 | 對手場百分位中位 | 進前 6% |", "|---|---|---|---|---|---|---|---|"]
for name, sub in [("全部", df)] + list(df.groupby("season")):
    L.append(f"| {name} | {len(sub)} | {sub.ret.mean():+.2%} | {sub.ex.mean():+.2%} | {tstat(sub.ex):+.2f} | "
             f"{(sub.ex > 0).mean():.0%} | {sub.pct.median():.0%} | {(sub.pct >= .94).mean():.0%} |")
txt = "\n".join(L)
open(f"results/final_month{'' if STRAT == 'rev_confirm' else '_' + STRAT}.md", "w", encoding="utf-8").write(txt)
print(txt)
