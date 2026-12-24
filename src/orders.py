"""目標權重 → 整張下單量。只用 T−1 收盤價（下單時唯一已知的價格）。

設計：
  1. 權重夾到 SAFE 上限（吸收 VWAP→收盤的漂移）
  2. 換手帶：與現有部位差距 < band 就不動（一買一賣成本約 0.6%）
  3. 壓力現金：買單以 prev_close×(1+stress_up)、賣單以 ×(1−stress_dn) 估，現金仍 ≥ 0
     （stress=0.10 是 SPEC §3 的漲跌停假設；回測可調小看資金閒置代價）
  4. 基準現金比例 > cash_max_safe 時，把多的錢補進有空間的持股
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from rules import FEE, LOT, TAX, TSMC


@dataclass(frozen=True)
class SafeParams:
    tsmc_max: float = 0.225
    single_max: float = 0.095      # 1005 更新後放寬（原 0.09）
    n_min: int = 21
    n_max: int = 29
    cash_target: float = 0.02      # 期望保留現金（占 NAV）
    cash_max_safe: float = 0.06    # 1028 cashfill_1028：buy_cap 8.33% 下核心補不滿、現金卡 ~12% → 多的補進離上限遠的持股（原 0.15）。平台口徑 165 窗 0 作廢；每窗 +0.11%/+0.25%（2013–22／2023+）
    stress_up: float = 0.10        # 買單壓力漲幅
    stress_dn: float = 0.10        # 賣單壓力跌幅
    band: float = 0.01             # 換手帶（占 NAV）
    sell_fail_worst: bool = False  # 10/19 改 False＝換股日同日賣買完成（165 窗 0 警告、P(前6) 15.9%→15.7% 雜訊內，換股日現金 11–19%→5–11%）
                                   # True＝壓力現金假設「最大一筆賣單」臨時停牌不成交（例：6919 康霈 2025-07-15），換股會拆兩天
    tsmc_hard: float = 0.25        # 2330 官方上限（反事實實驗可放寬）
    buy_stress: float = 0.10       # 1028 平台實測：1815 加碼後(當日價)10.08% → 全日交易不成立＋記違規。改回 0.10（buy_cap≈8.33%）。舊註：1005 FAQ：規劃時合規、價格波動超限有寬限 → 不再需要加碼日漲停壓力（原 0.10）。註3：加碼當日超限不給寬限 → 有買進的檔，在「該檔+10%、其餘−10%」下仍要 ≤ HARD


def buy_cap(code: str, sp: SafeParams) -> float:
    """有買進的那檔，交易後權重上限：1.1w / (1.1w + 0.9(1−w)) ≤ HARD 上限。"""
    hard = sp.tsmc_hard if code == TSMC else 0.10
    u, d = 1 + sp.buy_stress, 1 - sp.buy_stress
    return min(_cap(code, sp), hard * d / (u - hard * (u - d)))


def _cap(code: str, sp: SafeParams) -> float:
    return sp.tsmc_max if code == TSMC else sp.single_max


def stress_cash(cash: float, orders: dict[str, int], pc: dict[str, float],
                up: float, dn: float, sell_fail_worst: bool = False, no_fund: frozenset = frozenset()) -> float:
    """壓力情境下的交易後現金。sell_fail_worst：最大一筆賣單視為不成交。
    no_fund：前一日沒有成交（停牌／下市中）的持股，賣單很可能不成交 → 不計入資金來源。"""
    c = cash
    sells = []
    for k, d in orders.items():
        if d > 0:
            c -= d * LOT * pc[k] * (1 + up) * (1 + FEE)
        elif d < 0 and k not in no_fund:
            sells.append(-d * LOT * pc[k] * (1 - dn) * (1 - FEE - TAX))
    if sell_fail_worst and sells:
        sells.remove(max(sells))
    return c + sum(sells)


def make_orders(target_w: dict[str, float], shares: dict[str, float], cash: float,
                pc: dict[str, float], sp: SafeParams = SafeParams(),
                frozen: set[str] = frozenset(), illiquid: set[str] = frozenset()) -> dict[str, int]:
    """回傳 {code: delta_lots}（正買負賣）。target_w 未列出的持股＝全部賣出（整張部分）。

    frozen：當日不能調整的代號（股數變動日）——只允許出清，其餘維持現狀，且不計入資金來源。
    """
    lots_now = {k: int(s // LOT) for k, s in shares.items() if s >= LOT}
    nav = sum(s * pc[k] for k, s in shares.items() if s > 0) + cash

    nf = frozenset(illiquid)
    w = {k: min(v, _cap(k, sp)) for k, v in target_w.items() if v > 0 and pc.get(k, 0) > 0 and k not in nf}
    tot = sum(w.values())
    room = 1 - sp.cash_target
    if tot > room:
        w = {k: v * room / tot for k, v in w.items()}

    want: dict[str, int] = {}
    for k, v in w.items():
        px = pc[k] * LOT
        n = max(1, math.floor(v * nav / px))           # 有給權重就至少 1 張（stub）
        while n > 1 and n * px / nav > _cap(k, sp):
            n -= 1
        cur = lots_now.get(k, 0)
        if cur and abs(n - cur) * px / nav < sp.band and cur * px / nav <= _cap(k, sp):
            n = cur
        if n > cur:                                     # 加碼：受 buy_cap 限制（不強迫賣到 buy_cap）
            n = max(cur, min(n, math.floor(buy_cap(k, sp) * nav / px)), 1 if cur == 0 else 0)
        want[k] = n

    orders = {k: want.get(k, 0) - lots_now.get(k, 0) for k in set(want) | set(lots_now)}
    orders = {k: d for k, d in orders.items()
              if d and (k not in frozen or lots_now.get(k, 0) + d == 0)}
    w = {k: v for k, v in w.items() if k not in frozen}          # 凍結檔不參與後續加碼

    # 壓力現金 < 0 → 先把所有買單等比例縮（stub 保底 1 張），再逐張微調
    sc = stress_cash(cash, orders, pc, sp.stress_up, sp.stress_dn, sp.sell_fail_worst, nf)
    if sc < 0:
        buy_cost = sum(d * LOT * pc[k] * (1 + sp.stress_up) * (1 + FEE) for k, d in orders.items() if d > 0)
        f = max(0.0, (buy_cost + sc) / buy_cost)
        for k, d in list(orders.items()):
            if d > 0:
                orders[k] = max(math.floor(d * f), 1 if lots_now.get(k, 0) == 0 else 0)
        orders = {k: d for k, d in orders.items() if d}
    for _ in range(500):
        if stress_cash(cash, orders, pc, sp.stress_up, sp.stress_dn, sp.sell_fail_worst, nf) >= 0:
            break
        buys = [k for k, d in orders.items() if d > 0]
        if not buys:
            break
        k = max(buys, key=lambda x: orders[x] * pc[x])
        step = max(1, orders[k] // 20)
        orders[k] -= step
        if lots_now.get(k, 0) + orders[k] <= 0 and k in w:   # 保住 stub 一張
            orders[k] = 1 - lots_now.get(k, 0)
            if orders[k] <= 0:
                orders.pop(k)
        if orders.get(k) == 0:
            orders.pop(k)

    # 基準現金太多 → 補進有空間的持股（壓力現金仍要 ≥ 0）
    def base_cash(o):
        return stress_cash(cash, o, pc, 0.0, 0.0)
    for _ in range(2000):
        if base_cash(orders) / nav <= sp.cash_max_safe:
            break
        post = {k: lots_now.get(k, 0) + orders.get(k, 0) for k in w}
        cand = [k for k in post if (post[k] + 1) * LOT * pc[k] / nav <= buy_cap(k, sp)]
        if not cand:
            break
        k = min(cand, key=lambda x: post[x] * pc[x] / buy_cap(x, sp))
        trial = dict(orders)
        add = max(1, int(0.002 * nav / (pc[k] * LOT)))
        add = min(add, max(1, math.floor(buy_cap(k, sp) * nav / (pc[k] * LOT)) - post[k]))
        trial[k] = trial.get(k, 0) + add
        if stress_cash(cash, trial, pc, sp.stress_up, sp.stress_dn, sp.sell_fail_worst, nf) < 0:
            break
        orders = trial
    return {k: d for k, d in orders.items() if d}


def pretrade_check(shares: dict[str, float], cash: float, orders: dict[str, int],
                   pc: dict[str, float], universe: set[str],
                   sp: SafeParams = SafeParams()) -> list[str]:
    """SPEC §3 的 C0–C5 精簡版（SAFE 層），回傳問題清單。完整 checker+repair 另見 SPEC §3。"""
    issues = []
    post = dict(shares)
    for k, d in orders.items():
        if d < 0 and -d * LOT > shares.get(k, 0):
            issues.append(f"C0_oversell({k})")
        post[k] = post.get(k, 0) + d * LOT
    post = {k: s for k, s in post.items() if s > 0}
    if any(k not in universe for k, d in orders.items() if d > 0):
        issues.append("C1_buy_outside")
    if not (sp.n_min <= len(post) <= sp.n_max):
        issues.append(f"C2_n({len(post)})")
    if stress_cash(cash, orders, pc, sp.stress_up, sp.stress_dn, sp.sell_fail_worst) < 0:
        issues.append("C3_stress_cash_negative")
    bc = stress_cash(cash, orders, pc, 0, 0)
    nav = sum(s * pc[k] for k, s in post.items()) + bc
    if bc / nav > sp.cash_max_safe:
        issues.append(f"C4_cash({bc / nav:.3f})")
    for k, s in post.items():
        if s * pc[k] / nav > _cap(k, sp) + 5e-4:   # 容忍手續費造成的 NAV 微差
            issues.append(f"C5_w({k}={s * pc[k] / nav:.3f})")
    return issues
