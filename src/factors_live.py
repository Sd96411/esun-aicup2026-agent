"""V6 core5 因子（每日可重算版）。定義照 quant_v5/factors_v2.py 與 quant_v6/factors_new.py，延遲照 V6：
  G_revHigh   ＝ 近 2 個月營收平均 ÷ 近 12 個月營收最大值    月頻→日頻，額外延 21 交易日   方向 +
  G_rev3v12   ＝ 近 3 個月營收平均 ÷ 近 12 個月營收平均      同上                          方向 +
  N_fhold     ＝ 外資及陸資持股比率                          日頻                          方向 +
  C_holders_chg＝ 集保總人數 4 週變化率                      週頻→日頻，額外延 5 交易日    方向 −
  C_shortMargin＝ 融券餘額 ÷ 融資餘額                         日頻                          方向 −
全部再保守 shift(1) 交易日（V6 core.daily 慣例：t 日收盤才算已知）。
回測與每日管線共用；backtest/check_core5.py 驗證與 V6 面板一致。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CORE5 = {"revHigh": 1, "rev3v12": 1, "fhold": 1, "holders_chg": -1, "shortMargin": -1}
LAG_M, LAG_W = 21, 5


def _daily(df: pd.DataFrame, idx: pd.DatetimeIndex, lag: int) -> pd.DataFrame:
    d = pd.DataFrame(df).copy()
    d.index = pd.to_datetime(d.index)
    d = d[~d.index.duplicated(keep="last")].sort_index()
    d.columns = d.columns.astype(str)
    d = d.reindex(d.index.union(idx)).ffill().reindex(idx)
    return d.shift(lag)


def build(idx: pd.DatetimeIndex, raw: dict) -> dict[str, pd.DataFrame]:
    """raw：FinLab 原始表 {rev, fhold, holders, short, margin}（寬表）。回傳日頻面板（index＝交易日）。"""
    rev = pd.DataFrame(raw["rev"])
    rev.index = pd.to_datetime(rev.index)
    out = {
        "revHigh": _daily(rev.rolling(2).mean() / rev.rolling(12).max(), idx, LAG_M + 1),
        "rev3v12": _daily(rev.rolling(3).mean() / rev.rolling(12).mean(), idx, LAG_M + 1),
        "fhold": _daily(raw["fhold"], idx, 1),
    }
    h = pd.DataFrame(raw["holders"])
    h.index = pd.to_datetime(h.index)
    out["holders_chg"] = _daily(h / h.shift(4) - 1, idx, LAG_W + 1)
    sb, mg = pd.DataFrame(raw["short"]), pd.DataFrame(raw["margin"])
    out["shortMargin"] = _daily((sb / mg).replace([np.inf, -np.inf], np.nan), idx, 1)
    return out


def fetch_raw() -> dict:
    from finlab import data
    return dict(rev=data.get("monthly_revenue:當月營收"),
                fhold=data.get("foreign_investors_shareholding:全體外資及陸資持股比率"),
                holders=data.get("etl:inventory:全部人數"),
                short=data.get("margin_transactions:融券今日餘額"),
                margin=data.get("margin_transactions:融資今日餘額"))


def core5_score(panels: dict, universe: list[str], asof) -> pd.Series:
    """asof（含）以前最新一列，股池內百分位，依方向翻轉後等權；至少 3 個因子有值。"""
    parts = []
    for k, sgn in CORE5.items():
        x = panels[k].reindex(columns=universe).loc[:asof].iloc[-1].rank(pct=True)
        parts.append(x if sgn > 0 else 1 - x)
    P = pd.concat(parts, axis=1)
    return P.mean(axis=1).where(P.notna().sum(axis=1) >= 3)
