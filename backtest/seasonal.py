"""比賽季節性與族群補漲研究（TASK_seasonal.md）。

視窗：比賽類比＝每年第一個 >= 10/26 的交易日起 24 日；對照組＝每月第一個 >= 26 日的交易日起 24 日。
報酬：首日 VWAP 進、末日收盤出（含公司行動與股息，同 windows.growth），對 PIT 150 檔等權取超額。
訊號全部只用 T−1 以前的資料。每個視窗算一個 Spearman IC 與五分位 Q5−Q1，再對視窗序列做 t（不 pooled）。
用法：python -X utf8 seasonal.py  → results/seasonal_summary.md、results/seasonal_windows.csv
"""
from __future__ import annotations

import pickle
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

import data
from windows import growth

OUT = Path(__file__).resolve().parent / "results"
import os
KG = Path(os.environ.get("ESUN_KG_DB", Path(__file__).resolve().parents[1] / "knowledge_graph" / "stock_kg.sqlite"))   # 選用：只有 themes() 需要
N = 24


def load_extra(refresh=False):
    if not refresh:
        csv = data.load_extra()          # 沒有 FinLab／指定 ESUN_USE_CSV=1 時讀 dataset_csv/
        if csv is not None:
            return csv
    f = data.CACHE / "extra.pkl"
    if f.exists() and not refresh:
        return pickle.load(open(f, "rb"))
    data._login()
    from finlab import data as d

    def wide(k):
        x = pd.DataFrame(d.get(k))
        x.index = pd.to_datetime(x.index)
        return x
    ex = dict(sitc=wide("institutional_investors_trading_summary:投信買賣超股數"),
              vol=wide("price:成交股數"),
              rev=wide("monthly_revenue:當月營收"),
              rev_ly=wide("monthly_revenue:去年當月營收"))
    pickle.dump(ex, open(f, "wb"))
    return ex


def themes() -> dict[str, list[str]]:
    """stock → 子主題清單（成分 >= 3 檔者），沒有就用大主題。主題表是 2023-12 起的現況快照（輕微前視，見結論）。"""
    tm = pd.read_sql("select stock_id, theme, level from theme_membership", sqlite3.connect(KG))
    return tm


def window_starts(days: pd.DatetimeIndex, comp: bool) -> list[int]:
    out = []
    if comp:
        for y in range(2013, 2026):
            out.append(int(days.searchsorted(pd.Timestamp(f"{y}-10-26"))))
    else:
        for p in pd.period_range("2014-01", "2026-08", freq="M"):
            out.append(int(days.searchsorted(pd.Timestamp(f"{p.year}-{p.month:02d}-26"))))
    return [i for i in out if 61 <= i and i + N <= len(days)]


def signals(m, ex, tm, uni, i0, past_seas: dict) -> pd.DataFrame:
    d = m.days
    T1 = d[i0 - 1]
    c = m.close[uni].ffill()
    mom20 = c.iloc[i0 - 1] / c.iloc[i0 - 21] - 1
    mom60 = c.iloc[i0 - 1] / c.iloc[i0 - 61] - 1
    sitc = ex["sitc"].reindex(columns=uni).loc[:T1]
    vol = ex["vol"].reindex(columns=uni).loc[:T1]
    s20 = sitc.iloc[-20:].sum() / vol.iloc[-20:].sum().replace(0, np.nan)
    s60 = sitc.iloc[-60:].sum() / vol.iloc[-60:].sum().replace(0, np.nan)
    rev = ex["rev"].reindex(columns=uni).loc[:T1]          # 索引＝公布期限日 → <= T−1 都已公布
    rly = ex["rev_ly"].reindex(columns=uni).loc[:T1]
    yoy = (rev.iloc[-1] / rly.iloc[-1] - 1).clip(-1, 5)
    r3v12 = rev.iloc[-3:].mean() / rev.iloc[-12:].mean()
    rhigh = (rev.iloc[-1] >= rev.iloc[-12:].max()).astype(float).where(rev.iloc[-1].notna())

    # 族群內相對報酬：與同主題其他成員平均比（排除自己），子主題 >=3 檔優先，否則大主題
    sub = tm[(tm.level == "sub") & tm.stock_id.isin(uni)]
    top = tm[(tm.level == "top") & tm.stock_id.isin(uni)]
    sub = sub[sub.groupby("theme").stock_id.transform("nunique") >= 3]
    top = top[top.groupby("theme").stock_id.transform("nunique") >= 3]
    rel20, rel60, grp20 = {}, {}, {}
    for s in uni:
        g = sub[sub.stock_id == s].theme.tolist() or top[top.stock_id == s].theme.tolist()
        src = sub if sub[sub.stock_id == s].shape[0] else top
        peers = sorted(set(src[src.theme.isin(g)].stock_id) - {s})
        if not peers:
            continue
        rel20[s] = mom20[s] - mom20[peers].mean()
        rel60[s] = mom60[s] - mom60[peers].mean()
        grp20[s] = mom20[peers + [s]].mean()
    out = pd.DataFrame(dict(mom20=mom20, mom60=mom60, sitc20=s20, sitc60=s60, rev_yoy=yoy, rev_3v12=r3v12,
                            rev_high=rhigh, lag20=-pd.Series(rel20), lag60=-pd.Series(rel60),
                            grp20=pd.Series(grp20)))
    out["seas"] = pd.Series(past_seas)
    # 只在「族群本身強」（族群 20 日報酬高於股池中位）時的落後程度
    strong = out["grp20"] > out["grp20"].median()
    out["lag20_strong"] = out["lag20"].where(strong)
    out["lag60_strong"] = out["lag60"].where(strong)
    return out


SIGS = ["mom20", "mom60", "sitc20", "sitc60", "rev_yoy", "rev_3v12", "rev_high", "lag20", "lag60",
        "lag20_strong", "lag60_strong", "seas"]


def evaluate(sig: pd.DataFrame, ex_ret: pd.Series) -> dict:
    r = {}
    for k in SIGS:
        x = pd.concat([sig[k], ex_ret], axis=1, keys=["s", "r"]).dropna()
        if len(x) < 20 or x["s"].nunique() < 2:
            r[f"{k}_ic"] = r[f"{k}_ls"] = np.nan
            continue
        r[f"{k}_ic"] = x["s"].rank().corr(x["r"].rank())
        if k == "rev_high":
            r[f"{k}_ls"] = x.loc[x.s == 1, "r"].mean() - x.loc[x.s == 0, "r"].mean()
        else:
            q = pd.qcut(x["s"].rank(method="first"), 5, labels=False)
            r[f"{k}_ls"] = x.loc[q == 4, "r"].mean() - x.loc[q == 0, "r"].mean()
    return r


def run(comp: bool, m, ex, tm):
    d = m.days
    rows, hist = [], {}            # hist[(month)] → list of (year, excess series)
    for i0 in window_starts(d, comp):
        T0 = d[i0]
        uni = [c for c in data.pit_universe(m, T0) if c in m.close]
        g = growth(m, uni, i0, i0 + N - 1) - 1
        exr = g - g.mean()
        key = "comp" if comp else T0.month
        prev = hist.get(key, [])
        past = pd.concat([e for _, e in prev], axis=1) if len(prev) >= 3 else None
        past_seas = past.mean(axis=1).to_dict() if past is not None else {}
        sig = signals(m, ex, tm, uni, i0, past_seas)
        rows.append(dict(start=T0, n=len(uni), mkt=float(g.mean()), **evaluate(sig, exr)))
        hist.setdefault(key, []).append((T0.year, exr))
    return pd.DataFrame(rows), hist


def tstat(s):
    s = s.dropna()
    return s.mean() / (s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 2 else np.nan


NAMES = {"mom20": "20 日動能", "mom60": "60 日動能", "sitc20": "投信 20 日買超強度", "sitc60": "投信 60 日買超強度",
         "rev_yoy": "最新月營收 YoY", "rev_3v12": "營收 3 個月 / 12 個月", "rev_high": "月營收創 12 個月新高",
         "lag20": "族群內 20 日落後", "lag60": "族群內 60 日落後", "lag20_strong": "強族群內 20 日落後",
         "lag60_strong": "強族群內 60 日落後", "seas": "過去比賽季超額（季節性）"}


def main():
    m = data.load()
    ex = load_extra()
    tm = themes()
    comp, hist = run(True, m, ex, tm)
    allm, _ = run(False, m, ex, tm)
    comp.to_csv(OUT / "seasonal_comp_windows.csv", index=False, encoding="utf-8-sig")
    allm.to_csv(OUT / "seasonal_month_windows.csv", index=False, encoding="utf-8-sig")
    oth = allm[~allm.start.dt.month.isin([10])]

    L = ["# 比賽季節性與族群補漲研究", "",
         f"比賽類比視窗：{comp.start.min().date()} ~ {comp.start.max().date()}，共 {len(comp)} 年；"
         f"對照組：每月視窗 {len(allm)} 個（2014-01 ~ 2026-08）。報酬＝首日 VWAP→第 24 日收盤，對 PIT 150 檔等權超額。", "",
         "IC＝Spearman(訊號, 超額報酬)；Q5−Q1＝最高五分位減最低五分位的平均超額（rev_high 為創高組減其他）。",
         "t 值以「每個視窗一個值」計算。比賽季只有 13 個樣本，|t| < 2 都視為雜訊。", "",
         "| 訊號 | 比賽季 IC | t | IC>0 年數 | 比賽季 Q5−Q1 | 全年每月 IC | t | 每月 Q5−Q1 | t |",
         "|---|---|---|---|---|---|---|---|---|"]
    for k in SIGS:
        ci, cl = comp[f"{k}_ic"], comp[f"{k}_ls"]
        ai, al = allm[f"{k}_ic"], allm[f"{k}_ls"]
        L.append(f"| {NAMES[k]} | {ci.mean():+.3f} | {tstat(ci):+.2f} | {(ci > 0).sum()}/{ci.notna().sum()} | "
                 f"{cl.mean():+.2%} | {ai.mean():+.3f} | {tstat(ai):+.2f} | {al.mean():+.2%} | {tstat(al):+.2f} |")

    # H1 細節：歷年比賽季超額最高的個股（多重檢定警告）
    ex_tab = pd.concat({y: e for y, e in hist["comp"]}, axis=1)
    cnt = ex_tab.notna().sum(axis=1)
    stat = pd.DataFrame({"年數": cnt, "平均超額": ex_tab.mean(axis=1), "勝率": (ex_tab > 0).sum(axis=1) / cnt})
    stat = stat[stat["年數"] >= 8].sort_values("平均超額", ascending=False)
    # 隨機基準：打亂年份標籤下，最高平均超額的分布
    rng = np.random.default_rng(0)
    vals = ex_tab[cnt >= 8].values
    sims = []
    for _ in range(500):
        sh = np.array([rng.permutation(col[~np.isnan(col)]).tolist() + [np.nan] * np.isnan(col).sum() for col in vals.T]).T
        sims.append(np.nanmax(np.nanmean(sh, axis=1)))
    L += ["", "## H1：歷年比賽季平均超額最高的個股（至少 8 年在股池）", "",
          f"注意：{len(stat)} 檔裡挑第一名一定好看。把每年的超額在股票之間隨機打亂 500 次，"
          f"「第一名平均超額」的中位數是 {np.median(sims):+.1%}、95 分位 {np.quantile(sims, .95):+.1%}；"
          f"實際第一名 {stat['平均超額'].iloc[0]:+.1%}。", "",
          "| 代號 | 年數 | 平均超額 | 勝率 |", "|---|---|---|---|"]
    for sid, r in stat.head(10).iterrows():
        L.append(f"| {sid} | {int(r['年數'])} | {r['平均超額']:+.1%} | {r['勝率']:.0%} |")
    # 前一半年份的前 10 名，在後一半年份表現
    yrs = sorted(ex_tab.columns)
    a, b = yrs[: len(yrs) // 2], yrs[len(yrs) // 2:]
    ok = ex_tab[a].notna().sum(axis=1) >= 4
    top10 = ex_tab.loc[ok, a].mean(axis=1).nlargest(10).index
    L += ["", f"樣本外檢查：用 {a[0]}–{a[-1]} 挑出的前 10 名，在 {b[0]}–{b[-1]} 的比賽季平均超額 "
              f"{ex_tab.loc[top10, b].mean(axis=1).mean():+.2%}（等權，該期間股池平均＝0）。"]
    txt = "\n".join(L)
    (OUT / "seasonal_summary.md").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
