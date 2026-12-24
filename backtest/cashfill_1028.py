"""1028 違規後：加碼上限回到 buy_cap 8.33%，核心補不滿 → 現金卡在 ~10%。
提案：現金補進「權重低、離上限遠」的 fill 檔（分數第 11–22 名）＝把 make_orders 補現金門檻 cash_max_safe 從 15% 降下來。
引擎改用平台實測口徑（engine.BUY_RULE="close"：有買進的檔，交易後以當日收盤 > 10% → 全日作廢）。
變體：A_prod（現行）、B_fill6、C_fill4、R_old（buy_stress 0，對照「不設加碼緩衝」在真口徑下的作廢代價）
窗：月度 152 窗＋13 個比賽季；拆 2013–2022／2023+。
用法：python -X utf8 cashfill_1028.py → results/cashfill_1028.json、cashfill_1028_windows.csv
"""
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import data
import engine
import strategies as S
from seasonal import N, tstat, window_starts
from windows import growth, random_field

B = Path(__file__).resolve().parent
sys.path.insert(0, str(B.parent / "src"))
from orders import SafeParams  # noqa: E402

engine.BUY_RULE = "close"
SPLIT = pd.Timestamp("2023-01-01")
SP0 = SafeParams()
VAR = {"A_prod": SP0,
       "B_fill6": dataclasses.replace(SP0, cash_max_safe=0.06),
       "C_fill4": dataclasses.replace(SP0, cash_max_safe=0.04),
       "R_old": dataclasses.replace(SP0, buy_stress=0.0)}


def main():
    m = data.load()
    d = m.days
    rng = np.random.default_rng(0)
    rows = []
    starts = [(False, i) for i in window_starts(d, False)] + [(True, i) for i in window_starts(d, True)]
    for comp, s0 in starts:
        uni = [x for x in data.pit_universe(m, d[s0]) if x in m.close]
        g = growth(m, uni, s0, s0 + N - 1)
        field = random_field(g, rng, 500)
        b = float(growth(m, ["0050"], s0, s0 + N - 1).iloc[0] - 1)
        for v, sp in VAR.items():
            r = engine.run(m, S.Comp4Live(), d[s0], N, universe=uni, sp=sp)
            dl = r.daily
            rows.append(dict(comp=comp, start=d[s0], v=v, ex=r.ret - b, pct=float((field < r.ret).mean()),
                             warn=r.warnings, void_days=int(dl.warn.sum()), cash=float(dl.cash_ratio.mean()),
                             turn=float(dl.turnover.sum()), cost=float(dl.cost.sum() / dl.nav.iloc[0]),
                             max_w=float(dl.max_w.max()), dq=bool(r.disqualified)))
        print(d[s0].date(), flush=True)
    W = pd.DataFrame(rows)
    W.to_csv(B / "results" / "cashfill_1028_windows.csv", index=False, encoding="utf-8-sig")
    out = {}
    W["era"] = np.where(W.start < SPLIT, "2013-22", "2023+")
    for (v, era), g in W.groupby(["v", "era"]):
        a = g[~g.comp]
        out[f"{v}|{era}"] = dict(n=len(a), ex=float(a.ex.mean()), top6=float((a.pct >= .94).mean()),
                                 comp_ex=float(g[g.comp].ex.mean()) if g.comp.any() else None,
                                 cash=float(g.cash.mean()), cost=float(g.cost.mean()),
                                 warn_windows=int((g.warn > 0).sum()), dq=int(g.dq.sum()))
    p = W[~W.comp].pivot_table(index="start", columns="v", values="ex")
    for v in ["B_fill6", "C_fill4", "R_old"]:
        for era, sl in [("2013-22", p.index < SPLIT), ("2023+", p.index >= SPLIT)]:
            dd = (p[v] - p["A_prod"])[sl]
            out[f"diff {v}-A|{era}"] = dict(mean=float(dd.mean()), t=float(tstat(dd)), win=float((dd > 0).mean()))
    for k, x in out.items():
        print(k, x)
    (B / "results" / "cashfill_1028.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
