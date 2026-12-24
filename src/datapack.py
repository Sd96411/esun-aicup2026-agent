"""官方資料包（DataPack，docs/1013update/DataPack_規格書_v4.3.md）讀取：每日繳交前的持股／現金／前日淨值以此為準。

官方下單公式的「前日淨值」＝account.nav_tradable（不是 aum：aum 含應收配息配股，不能用來算比率）。
receivable_shares（應收配股）賽期內不可賣、不計檔數與權重 → 不併入 shares。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


class DataPackNotReady(RuntimeError):
    """前一交易日結算尚未產生（missing 含 prev_settlement）：account／holdings 為 null，須稍後重新下載。"""


@dataclass
class DataPack:
    trade_date: str
    as_of_date: str | None
    shares: dict[str, int]
    cash: float
    prev_nav: float                         # nav_tradable
    close: dict[str, float]                 # 持股的 as_of 收盤價（非持股的前收另由交易所資料補）
    receivable_shares: dict[str, int] = field(default_factory=dict)
    receivable_cash: float = 0.0
    prev_outcome: str = "none"
    void_reasons: list[str] = field(default_factory=list)
    excluded_codes: list[str] = field(default_factory=list)
    violations: int = 0
    notices: int = 0
    missing: list[str] = field(default_factory=list)


def load(path: Path, team_id: str | None = None) -> DataPack:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("doc_type") != "DataPack":
        raise ValueError(f"{path} 不是 DataPack")
    if team_id and d.get("team_id") != team_id:
        raise ValueError(f"team_id 不符：{d.get('team_id')} ≠ {team_id}")
    miss = list(d.get("missing") or [])
    if "prev_settlement" in miss or "prev_close" in miss or d.get("account") is None:   # 審查 #5：缺收盤價 → 淨值低估、亂賣
        raise DataPackNotReady(f"{d.get('trade_date')} 前一交易日結算尚未產生，請稍後重新下載資料包")
    a = d["account"]
    hold = d.get("holdings") or []
    pdo = d.get("prev_day_orders") or {}
    comp = d.get("compliance") or {}
    return DataPack(
        trade_date=d["trade_date"], as_of_date=d.get("as_of_date"),
        shares={h["code"]: int(h["shares"]) for h in hold if h.get("shares", 0) > 0},
        cash=float(a["cash"]), prev_nav=float(a["nav_tradable"]),
        close={h["code"]: float(h["close_price"]) for h in hold if h.get("close_price") is not None},
        receivable_shares={h["code"]: int(h["receivable_shares"]) for h in hold if h.get("receivable_shares", 0) > 0},
        receivable_cash=float(a.get("receivable_cash") or 0.0),
        prev_outcome=pdo.get("outcome", "none"), void_reasons=list(pdo.get("void_reasons") or []),
        excluded_codes=list(pdo.get("excluded_codes") or []),
        violations=int(comp.get("violations", 0)), notices=int(comp.get("notices", 0)), missing=miss)


def reconcile(dp: DataPack, my_shares: dict[str, float], my_cash: float, tol_cash: float = 1.0) -> list[str]:
    """自行記帳 vs 官方結算的差異（有差異時以官方為準覆寫自行記帳）。"""
    diff = []
    for c in sorted(set(dp.shares) | {k for k, v in my_shares.items() if v >= 1}):
        a, b = dp.shares.get(c, 0), int(my_shares.get(c, 0))
        if a != b:
            diff.append(f"{c} 股數 官方 {a:,} vs 自記 {b:,}")
    if abs(dp.cash - my_cash) > tol_cash:
        diff.append(f"現金 官方 {dp.cash:,.0f} vs 自記 {my_cash:,.0f}")
    if dp.prev_outcome == "voided":
        diff.append(f"前一日委託整批作廢：{dp.void_reasons}")
    if dp.excluded_codes:
        diff.append(f"前一日未成交（缺均價）：{dp.excluded_codes}")
    return diff
