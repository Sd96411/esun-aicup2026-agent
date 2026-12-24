"""初賽官方規則（比賽辦法 PDF 第六節）。純常數 + 純函式，回測與每日管線共用。

條號對照：
  (五) 成交價＝當日成交均價 VWAP        (八) 20–30 檔、2330≤25%、其他≤10%
  (九) 現金 < 25% NAV                    (十一) 手續費 0.1425%、證交稅 0.3%
  (十二)註1 除息金額期末才加回 NAV        (十三) Active Share 連 2 日 <20% → 失格
  (十四) 違規記警告、當日交易作廢、3 次失格  註3 價格漂移超限 5 交易日寬限
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

LOT = 1000
INIT_CASH = 1_000_000_000
FEE = 0.001425          # 買賣皆收，不打折
TAX = 0.003             # 賣出
TSMC = "2330"


@dataclass(frozen=True)
class Limits:
    n_min: int = 20
    n_max: int = 30
    tsmc_max: float = 0.25
    single_max: float = 0.10
    cash_min: float = 0.0          # 現金 >= 0
    cash_max: float = 0.25         # 現金 ≤ 25%（1005 更新：原為 < 25%）
    active_share_min: float = 0.15  # 1005 更新：前 15 大、< 15% 違規（原前 10 大、20%）
    as_top_n: int = 15
    drift_grace_days: int = 5      # 註3：第 6 個交易日仍超限才記警告
    max_warnings: int = 3
    as_consecutive_days: int = 2


HARD = Limits()


def cap_of(code: str, lim: Limits = HARD) -> float:
    return lim.tsmc_max if code == TSMC else lim.single_max


def trade_cost(buy_value: float, sell_value: float) -> float:
    """手續費＋證交稅（元）。取整規則未確認 → 不取整。"""
    return buy_value * FEE + sell_value * (FEE + TAX)


def official_orders(target_w: dict[str, float], shares: dict[str, float], prev_nav: float,
                    prev_close: dict[str, float]) -> dict[str, int]:
    """D-Plan 指南 ⑥ 官方演算法（不可手調），回傳 {代號: 張數增減}。

    目標股數 = floor(target_weight × 前日淨值 ÷ 前日收盤價 ÷ 1000) × 1000
    委託股數 = 目標股數 − 目前持有股數
    prev_close 必須是交易所公布、未經除權息調整的前日收盤價。
    目前持股含配股零股時，股數差不是 1000 的倍數 → 官方處理未確認，這裡只對整張部分下單。
    """
    out = {}
    for c, w in target_w.items():
        tgt_lots = math.floor(w * prev_nav / prev_close[c] / LOT + 1e-9)
        d = tgt_lots - int(shares.get(c, 0) // LOT)
        if d:
            out[c] = d
    return out


def weights_for_lots(lots: dict[str, int], prev_nav: float, prev_close: dict[str, float]) -> dict[str, float]:
    """反推：要讓官方公式剛好算出 lots 張，target_weight 該填多少。

    官方公式 floor(w×NAV÷價÷1000) ＝ n 的 w 區間是 [n, n+1)×1000×價÷NAV；取中點最不怕四捨五入，
    但高價股一張就占 ~2% 淨值，中點可能超過個股上限（10%／台積電 25%）→ 宣告值改壓在上限下緣（仍在區間內）。
    """
    out = {}
    for c, n in lots.items():
        if n <= 0:
            out[c] = 0.0
            continue
        unit = LOT * prev_close[c] / prev_nav
        lo, mid = n * unit, (n + 0.5) * unit
        cap = (0.25 if c == TSMC else 0.10) - 1e-4
        out[c] = mid if mid <= cap or lo > cap else max(cap, lo + 1e-9)
    return out


@dataclass
class Settlement:
    """單日結算結果（官方視角）。"""
    nav: float
    cash: float
    weights: dict[str, float]
    violations: list[str] = field(default_factory=list)
    drift_over: dict[str, int] = field(default_factory=dict)  # 更新後的漂移計數器


def judge(shares: dict[str, float], cash: float, close: dict[str, float],
          bought: set[str], universe: set[str], drift_over: dict[str, int],
          lim: Limits = HARD) -> Settlement:
    """以收盤價結算一個組合，回傳違規清單（空＝合法）。

    shares     交易後持股（股數）
    bought     當日「委託規劃時」就已超限的代號（以前日收盤、前日淨值估算）。
               主辦方 FAQ：規劃時合規、之後因價格波動超限 → 視為價格波動，5 個交易日寬限；
               規劃時就超限才算「加碼造成」，當日即記警告。
    drift_over 前一日為止每檔連續漂移超限天數（恢復合規後歸零，再超限算新事件）
    """
    mv = {c: s * close[c] for c, s in shares.items() if s > 0}
    nav = sum(mv.values()) + cash
    w = {c: v / nav for c, v in mv.items()}
    viol: list[str] = []

    if cash < lim.cash_min:
        viol.append(f"cash_negative({cash:,.0f})")
    if cash / nav > lim.cash_max + 1e-12:
        viol.append(f"cash_ratio({cash / nav:.4f})")
    n = len(w)
    if not (lim.n_min <= n <= lim.n_max):
        viol.append(f"n_holdings({n})")
    outside = sorted(c for c in w if c not in universe)
    if outside:
        viol.append(f"outside_universe({','.join(outside)})")

    new_drift: dict[str, int] = {}
    for c, wc in w.items():
        if wc <= cap_of(c, lim):
            continue
        if c in bought:
            viol.append(f"overweight_by_buy({c}={wc:.4f})")
            continue
        d = drift_over.get(c, 0) + 1
        new_drift[c] = d
        if d > lim.drift_grace_days:
            viol.append(f"overweight_drift_day{d}({c}={wc:.4f})")
    return Settlement(nav, cash, w, viol, new_drift)


def active_share(port_w: dict[str, float], etf_w: dict[str, float],
                 normalize: bool, top_n: int = 15, etf_top_n: int | None = None) -> float:
    """AS = ½ Σ|w_p − w_b|，兩邊各取前 10 大的聯集。

    normalize=False：口徑 A，權重用占 NAV（或占 ETF 淨值）比例
    normalize=True ：口徑 B，前 10 大各自正規化到 100%
    官方口徑未確認 → 呼叫端兩種都算、取較小值。
    """
    p = dict(sorted(port_w.items(), key=lambda kv: -kv[1])[:top_n])
    b = dict(sorted(etf_w.items(), key=lambda kv: -kv[1])[:etf_top_n or top_n])
    if normalize:
        sp, sb = sum(p.values()) or 1.0, sum(b.values()) or 1.0
        p = {k: v / sp for k, v in p.items()}
        b = {k: v / sb for k, v in b.items()}
    keys = set(p) | set(b)
    return 0.5 * sum(abs(p.get(k, 0.0) - b.get(k, 0.0)) for k in keys)


def active_share_min(port_w: dict[str, float],
                     etfs: dict[str, dict[str, float]], top_n: int = 15) -> tuple[float, str]:
    """對每檔主動 ETF 取各口徑的最小值，再取所有 ETF 中最小者。
    1005 更新辦法：我方前 15 大 vs ETF 前 15 大、門檻 15%（10/10 已向主辦方確認 ETF 側也是前 15 大）。
    權重口徑（占淨值 vs 前 15 大正規化）未公告 → 兩種都算取小。"""
    best, who = 1.0, ""
    for etf_id, bw in etfs.items():
        a = min(active_share(port_w, bw, nz, top_n, et) for nz in (False, True) for et in (top_n,))
        if a < best:
            best, who = a, etf_id
    return best, who
