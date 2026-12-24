"""Post-mortem numbers: NAV path vs benchmarks, beta, drawdown, group attribution, worst days.

初賽檢討數字：淨值路徑 vs 基準、beta、回撤、族群歸因、最差日。
Needs the official daily DataPacks in ops/datapack/ (not distributed) and a FinLab account.
Usage: python -X utf8 postmortem/postmortem.py
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from finlab import data  # noqa: E402

FINAL_DATE, FINAL_RET = "2026-11-27", -0.1801      # official final cumulative return (leaderboard)

DP = sorted((ROOT / "ops/datapack").glob("*.json"))
packs = [json.loads(p.read_text(encoding="utf-8-sig")) for p in DP]
nav = {pd.Timestamp(d["as_of_date"]): d["account"]["aum"] for d in packs}
nav[pd.Timestamp(FINAL_DATE)] = 1e9 * (1 + FINAL_RET)
nav = pd.Series(nav).sort_index()

close = data.get("price:收盤價")
bm = data.get("benchmark_return:發行量加權股價報酬指數").iloc[:, 0]
uni = pd.read_csv(ROOT / "data/universe_150.csv", dtype=str)["code"].tolist()
days = close.loc["2026-10-20":FINAL_DATE].index
base = days[days < "2026-10-27"][-1]
idx = days[days >= "2026-10-27"]
print("base", base.date(), "days", len(idx), idx[0].date(), idx[-1].date())

# Fill missing NAV days (no DataPack) with previous day's holdings x close
full = pd.Series(index=idx, dtype=float)
for d in idx:
    if d in nav.index:
        full[d] = nav[d]
miss = full[full.isna()].index
print("missing NAV days", [d.date() for d in miss])
hold = {pd.Timestamp(p["as_of_date"]): ({h["code"]: h["shares"] for h in p["holdings"]}, p["account"]["cash"]) for p in packs}
for d in miss:
    prev = max(k for k in hold if k < d)
    sh, cash = hold[prev]
    full[d] = sum(s * close.loc[d, c] for c, s in sh.items()) + cash
nav_s = pd.concat([pd.Series({base: 1e9}), full])
ours = nav_s / 1e9 - 1

ret = close.pct_change()
ser = {
    "ours": nav_s.pct_change().dropna(),
    "TAIEX_TR": bm.pct_change().reindex(idx),
    "0050": ret["0050"].reindex(idx),
    "2330": ret["2330"].reindex(idx),
    "pool_EW": ret[uni].reindex(idx).mean(axis=1),
    "00984A": ret["00984A"].reindex(idx) if "00984A" in ret else None,
}
tot = {k: (1 + v).prod() - 1 for k, v in ser.items() if v is not None}
print("\nperiod return", {k: f"{v:+.2%}" for k, v in tot.items()})
uni_tot = close[uni].loc[idx[-1]] / close[uni].loc[base] - 1
print("pool stock return: median", f"{uni_tot.median():+.2%}", " Q3", f"{uni_tot.quantile(.75):+.2%}",
      " Q1", f"{uni_tot.quantile(.25):+.2%}")


def mdd(r):
    c = (1 + r).cumprod()
    return (c / c.cummax() - 1).min()


print("max drawdown", {k: f"{mdd(v):.1%}" for k, v in ser.items() if v is not None})
o, m = ser["ours"], ser["0050"]
print(f"beta(0050) {o.cov(m) / m.var():.2f}  corr {o.corr(m):.2f}  daily vol ours {o.std():.2%} / 0050 {m.std():.2%}")
t2 = ser["TAIEX_TR"]
print(f"beta(TAIEX) {o.cov(t2) / t2.var():.2f}")
up, dn = m > 0, m < 0
print(f"up days ours {o[up].mean():+.2%} vs 0050 {m[up].mean():+.2%}; down days ours {o[dn].mean():+.2%} vs 0050 {m[dn].mean():+.2%}")
df = pd.DataFrame({"ours": o, "0050": m, "pool": ser["pool_EW"]})
df["excess_vs_0050"] = df["ours"] - df["0050"]
print("\nworst 6 days\n", df.nsmallest(6, "ours").map(lambda x: f"{x:+.2%}").to_string())
print("\nworst 6 excess days\n", df.nsmallest(6, "excess_vs_0050").map(lambda x: f"{x:+.2%}").to_string())
print("\nbest 4 excess days\n", df.nlargest(4, "excess_vs_0050").map(lambda x: f"{x:+.2%}").to_string())

# Group attribution: as-of weight x next-day stock return (intraday rebalancing ignored)
SHIP = {"2603", "2609", "2615"}
grp = {}
pk = {pd.Timestamp(p["as_of_date"]): p for p in packs}
for i, d in enumerate(idx[:-1]):
    if d not in pk:
        continue
    nd, p = idx[i + 1], pk[d]
    navd = p["account"]["nav_tradable"]
    for h in p["holdings"]:
        c, w = h["code"], h["shares"] * h["close_price"] / navd
        g = "shipping" if c in SHIP else ("fill(<2%)" if w < 0.02 else ("6446" if c == "6446" else "electronics/AI core"))
        grp[g] = grp.get(g, 0) + w * (close.loc[nd, c] / close.loc[d, c] - 1)
print("\ngroup contribution (arithmetic sum, approx.)", {k: f"{v:+.2%}" for k, v in grp.items()})
first, last = pk[idx[0]], pk[max(pk)]
top = lambda p: sorted(((h["code"], round(h["tradable_weight"], 3)) for h in p["holdings"]), key=lambda x: -x[1])[:12]  # noqa: E731
print("first-day holdings", top(first))
print("last holdings", top(last))
core = [h["code"] for h in first["holdings"] if h["tradable_weight"] > 0.05]
print("first-day core period return", {c: f"{close.loc[idx[-1], c] / close.loc[base, c] - 1:+.1%}" for c in core})
print("first-day core percentile in pool", {c: round(uni_tot.rank(pct=True).get(c, np.nan), 2) for c in core})
print("\nNAV path", {d.strftime("%m/%d"): f"{v:+.1%}" for d, v in ours.items()})
