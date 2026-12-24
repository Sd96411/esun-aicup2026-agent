"""TEJ 月營收盈餘（PRO APP 匯出 xlsx）→ 長表＋與 FinLab 月營收雙來源比對＋「實際發布日」版營收面板。

輸入：$ESUN_TEJ_DIR/月營收盈餘*.xlsx（TEJ 匯出檔，需自有授權）（代號、年月、營收發布日、單月營收(千元)、去年單月營收(千元)…）
輸出：../data/tej/avsale.csv（sid, ym, annd, rev, rev_ly）、results/tej_rev_check.md
用法：python -X utf8 tej_rev.py
"""
from __future__ import annotations

from pathlib import Path

import os

import numpy as np
import pandas as pd

B = Path(__file__).resolve().parent
SRC = Path(os.environ.get("ESUN_TEJ_DIR", B.parent / "data" / "tej_export"))
OUT = B.parent / "data" / "tej" / "avsale.csv"


def load_tej() -> pd.DataFrame:
    files = sorted(SRC.glob("月營收盈餘*.xlsx"), key=lambda f: f.stat().st_mtime)   # 新匯出的排後面、重複月份以它為準
    if OUT.exists() and (not files or OUT.stat().st_mtime >= files[-1].stat().st_mtime):
        d = pd.read_csv(OUT, dtype={"sid": str}, parse_dates=["ym", "annd"])
        return d
    parts = []
    for f in files:
        x = pd.read_excel(f, usecols=["代號", "年月", "營收發布日", "單月營收(千元)", "去年單月營收(千元)"], dtype={"代號": str})
        parts.append(x)
    d = pd.concat(parts, ignore_index=True)
    d.columns = ["sid", "ym", "annd", "rev", "rev_ly"]
    d["sid"] = d["sid"].astype(str).str.strip()
    d["ym"] = pd.to_datetime(d["ym"], format="%Y/%m")
    d["annd"] = pd.to_datetime(d["annd"], format="%Y/%m/%d", errors="coerce")
    d = d.dropna(subset=["ym", "rev"]).drop_duplicates(["sid", "ym"], keep="last").sort_values(["sid", "ym"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT, index=False, encoding="utf-8-sig")
    return d


def panels(d: pd.DataFrame):
    """月 × 股票 的營收與發布日（index＝營收所屬月份月初）。"""
    rev = d.pivot(index="ym", columns="sid", values="rev").sort_index()
    annd = d.pivot(index="ym", columns="sid", values="annd").reindex(rev.index)
    return rev, annd


def rev3v12_asof(rev: pd.DataFrame, annd: pd.DataFrame, uni: list[str], asof) -> pd.Series:
    """asof（含）以前已發布的月份中，每檔自己的最近 3 個月平均 ÷ 最近 12 個月平均。"""
    cols = [c for c in uni if c in rev.columns]
    r = rev[cols].where(annd[cols] <= pd.Timestamp(asof))
    r = r[r.index <= pd.Timestamp(asof)]
    out = {}
    for c in cols:
        s = r[c].dropna()
        if len(s) >= 12:
            out[c] = s.iloc[-3:].mean() / s.iloc[-12:].mean()
    return pd.Series(out).reindex(uni)


def main():
    from seasonal import load_extra
    d = load_tej()
    fl = load_extra()["rev"]                               # FinLab：index＝申報期限日（次月 10 日附近），單位千元
    fl_long = fl.stack().rename("fl").reset_index()
    fl_long.columns = ["deadline", "sid", "fl"]
    fl_long["ym"] = (fl_long["deadline"].dt.to_period("M") - 1).dt.to_timestamp()
    m = d.merge(fl_long[["sid", "ym", "fl", "deadline"]], on=["sid", "ym"], how="inner")
    m["rel"] = (m["rev"] - m["fl"]).abs() / m["fl"].abs().replace(0, np.nan)
    bad = m[m["rel"] > 0.001]
    lag = (m["annd"] - m["deadline"]).dt.days
    early = (lag < 0).mean()
    L = ["# TEJ 月營收 vs FinLab 雙來源比對", "",
         f"TEJ 期間 {d.ym.min():%Y-%m} ~ {d.ym.max():%Y-%m}，{d.sid.nunique()} 檔、{len(d):,} 筆；可對齊 {len(m):,} 筆",
         f"- 營收數值差 > 0.1%：{len(bad):,} 筆（{len(bad) / len(m):.2%}）",
         f"- 發布日早於 FinLab 申報期限日的比例：{early:.1%}；提早天數中位數 {(-lag[lag < 0]).median():.0f} 天",
         f"- 發布日晚於期限日（延遲申報）：{(lag > 0).mean():.2%}", ""]
    if len(bad):
        L += ["差異最大的 10 筆：", "", "| 代號 | 年月 | TEJ | FinLab | 差 |", "|---|---|---|---|---|"]
        for r in bad.sort_values("rel", ascending=False).head(10).itertuples():
            L.append(f"| {r.sid} | {r.ym:%Y-%m} | {r.rev:,.0f} | {r.fl:,.0f} | {r.rel:.1%} |")
    (B / "results" / "tej_rev_check.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
