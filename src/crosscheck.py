"""資料雙來源交叉比對（每日 live_run 自動跑，結果寫進 D-Plan summary 的 notes／errors）。

收盤價：FinLab vs 證交所 MI_INDEX＋櫃買 dailyQuotes（官方收盤，免金鑰）
月營收：FinLab vs 公開資訊觀測站快照（data/mops_rev）；有 TEJ 匯出（data/tej/avsale.csv）時再比第三源
只比「委託後持股＋今日委託」的股票，網路失敗只記警告、不擋單。
"""
from __future__ import annotations

import pandas as pd
import requests

import revenue

H = {"User-Agent": "Mozilla/5.0"}
PX_TOL = 0.005      # 收盤差 0.5% 以上＝不一致
REV_TOL = 0.005


def _f(x) -> float:
    try:
        return float(str(x).replace(",", "").strip())
    except ValueError:
        return float("nan")


def official_close(d: pd.Timestamp) -> pd.Series:
    out, errs = {}, []
    try:                                           # 審查 #14：上市、上櫃各自容錯
        r = requests.get("https://www.twse.com.tw/exchangeReport/MI_INDEX",
                         params=dict(response="json", date=d.strftime("%Y%m%d"), type="ALLBUT0999"), headers=H, timeout=30).json()
        for t in r.get("tables", []):
            if t.get("fields") and "證券代號" in t["fields"]:
                i = t["fields"].index("收盤價")
                out.update({row[0].strip(): _f(row[i]) for row in t["data"]})
    except Exception as e:  # noqa: BLE001
        errs.append(f"證交所 {e!r}")
    try:
        r = requests.get("https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes",
                         params=dict(date=d.strftime("%Y/%m/%d"), response="json"), headers=H, timeout=30).json()
        for t in r.get("tables", []):
            if t.get("fields") and "代號" in t["fields"]:
                i = t["fields"].index("收盤")
                out.update({row[0].strip(): _f(row[i]) for row in t["data"]})
    except Exception as e:  # noqa: BLE001
        errs.append(f"櫃買 {e!r}")
    if errs and not out:
        raise RuntimeError("；".join(errs))
    return pd.Series(out, dtype=float)


def check_prices(fl_close: pd.Series, asof: pd.Timestamp, tickers) -> tuple[list[str], list[str]]:
    notes, errs = [], []
    try:
        off = official_close(asof)
    except Exception as e:  # noqa: BLE001
        return [f"⚠️ 收盤比對：官方來源抓取失敗 {e!r}"], []
    if off.empty:
        return [f"⚠️ 收盤比對：官方 {asof.date()} 無資料（休市或尚未公布）"], []
    bad, miss = [], []
    for c in sorted(tickers):
        a, b = fl_close.get(c), off.get(c)
        if pd.isna(b):
            miss.append(c)
        elif pd.isna(a) or abs(a / b - 1) > PX_TOL:
            bad.append(f"{c} FinLab {a} vs 官方 {b}")
    if bad:
        errs.append("收盤價雙來源不一致：" + "；".join(bad[:6]))
    else:
        notes.append(f"✅ 收盤雙來源一致（{len(tickers) - len(miss)} 檔對證交所／櫃買）")
    if miss:
        notes.append("⚠️ 官方無收盤（停牌？）：" + "、".join(miss[:8]))
    return notes, errs


def check_revenue(fl_rev: pd.DataFrame, tickers) -> list[str]:
    """fl_rev：FinLab 月營收寬表（index＝申報期限日）。比對各股最新月份。"""
    fl = fl_rev.stack().rename("rev").reset_index()
    fl.columns = ["deadline", "sid", "rev"]
    fl["sid"] = fl["sid"].astype(str)
    fl["ym"] = (fl["deadline"].dt.to_period("M") - 1).dt.to_timestamp()
    fl = fl.set_index(["sid", "ym"])["rev"]
    srcs = {"觀測站": revenue._mops_long().set_index(["sid", "ym"])["rev"]}
    if revenue.TEJ_CSV.exists():
        t = pd.read_csv(revenue.TEJ_CSV, dtype={"sid": str}, parse_dates=["ym"])
        srcs["TEJ"] = t.set_index(["sid", "ym"])["rev"]
    notes = []
    for name, s in srcs.items():
        s = s[s.index.get_level_values(0).isin(list(tickers))]
        if s.empty:
            notes.append(f"⚠️ 營收比對：{name} 沒有這些股票的資料")
            continue
        latest = s.index.get_level_values(1).max()
        s = s.xs(latest, level=1)
        bad, n = [], 0
        for c, v in s.items():
            a = fl.get((c, latest))
            if a is None or pd.isna(a):
                continue                                # FinLab 還沒收到＝正常（觀測站較快）
            n += 1
            if abs(a / v - 1) > REV_TOL:                  # 單位：兩邊都是千元
                bad.append(f"{c} FinLab {a:,.0f} vs {name} {v:,.0f}")
        tag = f"{latest:%Y-%m} 月營收 FinLab vs {name}"
        notes.append(f"⚠️ {tag} 不一致：" + "；".join(bad[:5]) if bad else f"✅ {tag} 一致（{n} 檔）")
    return notes
