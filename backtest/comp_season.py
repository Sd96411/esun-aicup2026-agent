"""只跑比賽季（每年第一個 >= 10/26 交易日起 24 日，2013–2025）的策略比較。
用法：python -X utf8 comp_season.py → results/comp_season.md
"""
import numpy as np
import pandas as pd

import data
import engine
import strategies as S
from windows import N_DAYS, growth, random_field

m = data.load()
d = m.days
rng = np.random.default_rng(0)
rows = []
for y in range(2013, 2026):
    i0 = int(d.searchsorted(pd.Timestamp(f"{y}-10-26")))
    uni = [c for c in data.pit_universe(m, d[i0]) if c in m.close]
    g = growth(m, uni, i0, i0 + N_DAYS - 1)
    field = random_field(g, rng, 1000)
    b = float(growth(m, ["0050"], i0, i0 + N_DAYS - 1).iloc[0] - 1)
    row = dict(year=y, start=d[i0].date(), r0050=b, field_p94=float(np.quantile(field, .94)))
    for nm, cls in S.ALL.items():
        r = engine.run(m, cls(), d[i0], N_DAYS, universe=uni)
        row[nm] = r.ret
        row[nm + "_pct"] = float((field < r.ret).mean())
        row[nm + "_warn"] = r.warnings
    rows.append(row)
df = pd.DataFrame(rows)
df.to_csv("results/comp_season.csv", index=False, encoding="utf-8-sig")
names = list(S.ALL)
L = ["# 比賽季策略比較（2013–2025，每年 10/26 起 24 個交易日）", "",
     "對手場＝1000 個隨機合規組合（20–30 檔、2330 5–25%、買進持有）；P94＝對手場第 94 百分位（約前 6%）。", "",
     "| 年 | 開始 | 0050 | " + " | ".join(names) + " | 對手場 P94 |", "|---" * (len(names) + 4) + "|"]
for _, r in df.iterrows():
    L.append(f"| {r.year} | {r.start} | {r.r0050:+.1%} | " +
             " | ".join(f"{r[n]:+.1%}（{r[n + '_pct']:.0%}）" for n in names) + f" | {r.field_p94:+.1%} |")
L += ["", "| 策略 | 平均 | 中位 | 贏 0050 年數 | 平均超額 vs 0050 | 百分位中位 | 進前 6% 年數 | 警告 |", "|---|---|---|---|---|---|---|---|"]
for n in names:
    ex = df[n] - df.r0050
    L.append(f"| {n} | {df[n].mean():+.2%} | {df[n].median():+.2%} | {(ex > 0).sum()}/{len(df)} | {ex.mean():+.2%} | "
             f"{df[n + '_pct'].median():.0%} | {(df[n + '_pct'] >= .94).sum()}/{len(df)} | {int(df[n + '_warn'].sum())} |")
txt = "\n".join(L)
open("results/comp_season.md", "w", encoding="utf-8").write(txt)
print(txt)
