"""自行記帳（D-Plan 指南 ⑥：前日淨值與持股由隊伍自行記帳）。官方結算公布後以官方為準覆寫。

狀態 JSON：{"date": "YYYY-MM-DD", "shares": {代號: 股數}, "cash": 元, "accrued_div": 元, "accrued_shares": {代號: 股數}, "nav": 元}
nav 是該日收盤的官方口徑 NAV（不含帳外股息，註1）。
"""
from __future__ import annotations

import json
from pathlib import Path

from rules import INIT_CASH, LOT, trade_cost


def initial(date: str) -> dict:
    return {"date": date, "shares": {}, "cash": float(INIT_CASH), "accrued_div": 0.0, "nav": float(INIT_CASH)}


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(state: dict, path: Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")


STOCK_DIV = {"tse_rights", "tse_mixed", "otc_div", "ann_stock"}


def apply_day(state: dict, date: str, orders: dict[str, int], vwap: dict[str, float],
              close: dict[str, float], events: list[tuple]) -> tuple[dict, list[str]]:
    """T 日：公司行動 → 委託以 VWAP 成交（無成交價不成交）→ 扣費 → 收盤估值。回傳 (新狀態, 紀錄)。

    events：(sid, mult, cash[, kind])。kind 屬配股類且 mult>1 → 1005 更新辦法：股數延後至期末返還（帳外累積）。
    """
    sh = dict(state["shares"])
    cash, acc, notes = state["cash"], state["accrued_div"], []
    acc_sh = dict(state.get("accrued_shares", {}))
    for ev in events:
        sid, mult, div = ev[:3]
        kind = ev[3] if len(ev) > 3 else ""
        if sh.get(sid, 0) > 0:
            acc += sh[sid] * div
            if kind in STOCK_DIV and mult > 1:
                acc_sh[sid] = acc_sh.get(sid, 0.0) + sh[sid] * (mult - 1)
                notes.append(f"{sid} 配股 {sh[sid] * (mult - 1):.0f} 股延後至期末返還；股息 {div}/股帳外累積")
            else:
                sh[sid] *= mult
                notes.append(f"{sid} 公司行動 ×{mult:.4f} 股息 {div}/股（帳外累積）")
    bv = sv = 0.0
    for sid, d in orders.items():
        px = vwap.get(sid)
        if not (px and px == px and px > 0):
            notes.append(f"{sid} 無成交價，{d:+d} 張未成交")
            continue
        v = abs(d) * LOT * px
        if d > 0:
            bv += v
            cash -= v
        else:
            sv += v
            cash += v
        sh[sid] = sh.get(sid, 0) + d * LOT
    cash -= trade_cost(bv, sv)
    sh = {k: v for k, v in sh.items() if v > 1e-6}
    nav = sum(v * close[k] for k, v in sh.items()) + cash
    return {"date": date, "shares": sh, "cash": cash, "accrued_div": acc, "accrued_shares": acc_sh, "nav": nav}, notes
