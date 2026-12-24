"""1005 規則更新後：comp4 核心權重 8.33%（原）vs 9.5%（規則放寬後可行）在新規則引擎下的比較。
新規則：AS 前 15 大／15%、現金 ≤ 25%、規劃時合規之超限給 5 日寬限、配股延後至期末。
用法：python -X utf8 rules1005_eval.py → results/rules1005.json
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
import strategy as SP  # noqa: E402
from orders import SafeParams  # noqa: E402

VAR = {"A_core8.33": (SP.Params(), SafeParams()),
       "B_core9.5": (dataclasses.replace(SP.Params(), core_cap=0.095), SafeParams(single_max=0.095, buy_stress=0.0))}


def main():
    m = data.load()
    d = m.days
    rng = np.random.default_rng(0)
    rows = []
    starts = [(False, i) for i in window_starts(d, False)] + [(True, int(d.searchsorted(pd.Timestamp(f"{y}-10-26")))) for y in range(2013, 2026)]
    for comp, s0 in starts:
        uni = [x for x in data.pit_universe(m, d[s0]) if x in m.close]
        g = growth(m, uni, s0, s0 + N - 1)
        field = random_field(g, rng, 500)
        b = float(growth(m, ["0050"], s0, s0 + N - 1).iloc[0] - 1)
        for v, (p, sp) in VAR.items():
            r = engine.run(m, S.Comp4Live(p), d[s0], N, universe=uni, check_as=True, sp=sp)
            rows.append(dict(comp=comp, start=d[s0], v=v, ex=r.ret - b, pct=float((field < r.ret).mean()), warn=r.warnings,
                             as_min=float(r.daily.as_min.min()), max_w=float(r.daily.max_w.max())))
    W = pd.DataFrame(rows)
    W.to_csv(B / "results" / "rules1005_windows.csv", index=False, encoding="utf-8-sig")
    out = {}
    for v, g in W.groupby("v"):
        a = g[~g.comp]
        out[v] = dict(all=float(a.ex.mean()), t=float(tstat(a.ex)), earn=float(a[a.start.dt.month.isin([3, 4, 7, 10])].ex.mean()),
                      comp=float(g[g.comp].ex.mean()), comp_win=int((g[g.comp].ex > 0).sum()), comp_top6=int((g[g.comp].pct >= .94).sum()),
                      top6=float((a.pct >= .94).mean()), warn_windows=int((g.warn > 0).sum()), as_min=float(g.as_min.min()),
                      max_w=float(g.max_w.max()))
        print(v, out[v], flush=True)
    p = W.pivot_table(index=["comp", "start"], columns="v", values="ex")
    dd = p["B_core9.5"] - p["A_core8.33"]
    out["diff"] = dict(all=float(dd.xs(False, level=0).mean()), t=float(tstat(dd.xs(False, level=0))), comp=float(dd.xs(True, level=0).mean()))
    print("B−A", out["diff"])
    (B / "results" / "rules1005.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
