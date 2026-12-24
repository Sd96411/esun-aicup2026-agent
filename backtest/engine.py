"""初賽逐日模擬引擎。

每個交易日 T 的順序（對應真實流程）：
  1. 公司行動生效（除權息日＝T）：股數×mult；除息金額記入帳外 accrued_div（註1）
  2. 策略在 T−1 收盤後決策：只看得到 ≤ T−1 的資料（Context 切片＝前視防護）
  3. 下單器轉整張；決策「全數成交」於 T 的 VWAP（無量時以前收成交，記 log）
  4. T 收盤估值 → rules.judge 結算
  5. 違規：記警告、當日交易作廢、以前一日組合（已含公司行動）計 NAV；3 次失格
  6. Active Share：每檔主動 ETF 兩種口徑取小；連 2 日 < 20% 標記失格
最終 NAV＝最後一日 NAV＋accrued_div。
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rules import (HARD, INIT_CASH, LOT, Limits, active_share_min, judge, official_orders,
                   trade_cost, weights_for_lots)  # noqa: E402
from orders import SafeParams, make_orders, pretrade_check  # noqa: E402

from data import Market, etf_snapshot  # noqa: E402


class Context:
    """策略看到的世界：所有表都已切到 T−1（含）為止。"""

    def __init__(self, m: Market, i: int, universe: list[str], shares: dict, cash: float,
                 day_no: int, n_days: int, close_ff: pd.DataFrame):
        self._m, self._i, self._pc = m, i, close_ff
        self.date = m.days[i]               # 交易日 T（決策是在 T−1 晚上做的）
        self.asof = m.days[i - 1]           # 可用資料的最後一天
        self.universe = universe
        self.shares = dict(shares)
        self.cash = cash
        self.day_no, self.n_days = day_no, n_days   # 第幾個比賽日（1 起算）、總日數

    def hist(self, name: str, lookback: int | None = None) -> pd.DataFrame:
        df = getattr(self._m, name).iloc[: self._i]
        return df if lookback is None else df.iloc[-lookback:]

    @property
    def prev_close(self) -> pd.Series:
        """T−1 收盤，已對 T 日公司行動調整（與 ctx.shares 同一口徑）。"""
        return self._pc

    spo_soon: set = set()       # 未來 5 個交易日內有現金增資除權（已公告）
    events_today: set = set()   # T 日股數會變動（分割／配股／減資）的代號（事前公告，T−1 晚上已知）

    def tradable(self, days: int = 5) -> list[str]:
        """股池中最近 days 日都有成交的股票（停牌/合併下市中的股票下單會不成交 → 檔數不足、現金超標）。"""
        v = self._m.vwap.iloc[max(0, self._i - days): self._i]
        return [c for c in self.universe if v[c].notna().all()]

    @property
    def category(self) -> dict:
        """產業別（靜態）。事件表、ETF 持股不開放給策略，避免看到未來的除權息與持股。"""
        return self._m.category


BUY_RULE = "plan"   # "plan"＝1005 FAQ 口徑（前收規劃超限才算加碼）；"close"＝1028 平台實測口徑
STOCK_DIV = {"tse_rights", "tse_mixed", "otc_div", "ann_stock"}     # 配股類（現增除權 tse_spo 另行處理）


@dataclass
class Result:
    daily: pd.DataFrame
    final_nav: float
    accrued_div: float
    warnings: int
    disqualified: str | None
    as_breach: str | None
    trades: pd.DataFrame
    log: list[str] = field(default_factory=list)
    strategy_errors: int = 0

    @property
    def ret(self) -> float:
        return self.final_nav / INIT_CASH - 1

    @property
    def mdd(self) -> float:
        nav = self.daily["nav"]
        return float((nav / nav.cummax() - 1).min())


def run(m: Market, strategy, start, n_days: int = 24, universe: list[str] | None = None,
        sp: SafeParams = SafeParams(), lim: Limits = HARD, check_as: bool = True,
        etf_date=None, roll_universe: bool = False, div_to_cash: bool = False,
        odd_to_cash: bool = False, hook=None, spo_no_comp: bool = True,
        stock_div_deferred: bool | None = None) -> Result:
    """roll_universe：長期回測用，每季初以 PIT 規則重建股池；被剔出的舊持股可續抱／賣出、不可加碼。
    div_to_cash：長期回測用，除息當日入現金（比賽規則註1 是期末才加回，10 年回測會讓股息閒置失真）。
    odd_to_cash：配股產生的零股（<1000 股的尾數）以參考價折現金。比賽中零股算不算持股檔數未確認，
      預設保留（保守）；長期回測必開，否則零股殘部位累積會讓檔數 >30、從此每天作廢。
    stock_div_deferred：1005 更新辦法——除權（配股）股數不在除權日返還，期末以最後一日收盤價納入 NAV。
      預設＝比賽模式開啟；長跑模式（div_to_cash=True）關閉，股數當日調整。
    spo_no_comp：現金增資除權（kind=tse_spo）時持有人不配新股、只承受除權跌價（比賽無法認購；主辦方是否補償未確認，預設保守）。"""
    days = m.days
    i0 = int(days.searchsorted(pd.Timestamp(start)))
    if i0 < 1 or i0 + n_days > len(days):
        raise ValueError(f"start={start} 超出資料範圍（需有 T−1 收盤與後 {n_days} 日行情）")
    idx = range(i0, i0 + n_days)
    from data import pit_universe
    if roll_universe:
        cache: dict = {}
        uni_by_day = {}
        for i in idx:
            q = days[i].to_period("Q")
            if q not in cache:
                cache[q] = pit_universe(m, days[i])
            uni_by_day[i] = cache[q]
        cols = sorted({c for u in cache.values() for c in u})
    else:
        if universe is None:
            universe = pit_universe(m, days[i0])
        uni_by_day = {i: list(universe) for i in idx}
        cols = list(universe)
    # 只保留股池欄位（名單外股票本來就不能買；加速約 20 倍）
    m = Market(close=m.close.reindex(columns=cols), vwap=m.vwap.reindex(columns=cols),
               amount=m.amount.reindex(columns=cols),
               mv=m.mv.reindex(columns=cols), market=m.market, category=m.category,
               events=m.events[m.events["sid"].isin(set(cols))], etf_hold=m.etf_hold)
    etfs = etf_snapshot(m, etf_date if etf_date is not None else days[i0]) if check_as else {}

    close_ff = m.close.ffill()
    ev = m.events[(m.events["date"] >= days[i0]) & (m.events["date"] <= days[idx[-1]])]
    ev_by_day = {d: g for d, g in ev.groupby("date")}

    shares: dict[str, float] = {}
    cash = float(INIT_CASH)
    accrued = 0.0
    warnings, dq, as_breach, as_streak = 0, None, None, 0
    drift: dict[str, int] = {}
    rows, trades, logs = [], [], []
    n_err = 0
    if stock_div_deferred is None:
        stock_div_deferred = not div_to_cash
    accrued_sh: dict[str, float] = {}        # 延後返還的配股股數（期末以最後收盤價計入）
    if hasattr(strategy, "reset"):
        strategy.reset()

    for k, i in enumerate(idx, start=1):
        T = days[i]
        universe = uni_by_day[i]
        legacy = {c for c, x in shares.items() if x > 0 and c not in universe}   # 被剔出股池的舊持股
        uni = set(universe) | legacy
        pc_raw = close_ff.iloc[i - 1]                       # 交易所前日收盤（官方公式用，未調整）
        prev_nav = sum(s * pc_raw[c] for c, s in shares.items() if s > 0) + cash   # 自行記帳的前日淨值
        # 1. 公司行動
        pc = pc_raw.copy()
        event_sids = set()          # 當日股數會變動（分割／配股／減資）的代號
        for r in ev_by_day.get(T, pd.DataFrame()).itertuples():
            if spo_no_comp and r.kind == "tse_spo":
                if shares.get(r.sid, 0) > 0:
                    logs.append(f"{T.date()} {r.sid} 現增除權（無法認購、不補償）：價格 ÷{r.mult:.4f}，股數不變")
                continue                      # 股數不變；收盤價自然反映除權跌價
            if abs(r.mult - 1) > 1e-9:
                event_sids.add(r.sid)
            if pd.notna(pc.get(r.sid)) and abs(r.mult - 1) > 1e-9:   # 前收換算成除權息參考價，與調整後股數同口徑（策略規劃用）；審查 #7：純現金除息不換算
                pc[r.sid] = (pc[r.sid] - r.cash) / r.mult
            if shares.get(r.sid, 0) > 0:
                old = shares[r.sid]
                if div_to_cash:
                    cash += old * r.cash
                else:
                    accrued += old * r.cash
                if stock_div_deferred and r.kind in STOCK_DIV and r.mult > 1:
                    accrued_sh[r.sid] = accrued_sh.get(r.sid, 0.0) + old * (r.mult - 1)   # 股數不變，配股延後
                else:
                    shares[r.sid] = old * r.mult
                if odd_to_cash and abs(r.mult - 1) > 1e-9:
                    odd = shares[r.sid] % LOT
                    if odd > 1e-6:
                        cash += odd * float(pc[r.sid])          # 參考價（已換算）
                        shares[r.sid] -= odd
                        if shares[r.sid] < 1e-6:
                            shares.pop(r.sid)
                logs.append(f"{T.date()} 公司行動 {r.sid} {r.kind} mult={r.mult:.4f} cash/股={r.cash:.3f}")
        ct = close_ff.iloc[i]
        vw = m.vwap.iloc[i]

        # 2. 決策（策略只看得到 ≤ T−1）
        ctx = Context(m, i, universe, shares, cash, k, len(idx), pc)
        ctx.events_today = set(event_sids)
        # 事前公告（約 1 個月前）的現增除權：未來 5 個交易日內
        nxt = days[i: i + 6]
        ctx.spo_soon = set(m.events[(m.events["kind"] == "tse_spo") & m.events["date"].isin(nxt)]["sid"])
        try:
            out = strategy.decide(ctx)
        except Exception as e:  # noqa: BLE001 — 管線降級：零交易提交（計數，避免 bug 偽裝成績效差）
            n_err += 1
            logs.append(f"{T.date()} 策略例外 → 零交易：{e!r}")
            out = None
        # 回傳 None＝零交易；mode="lots" 時回傳 {代號: 張數增減}；預設回傳目標權重
        bad_outside: list[str] = []
        if out is None:
            plan = {}
        elif getattr(strategy, "mode", "weights") == "lots":
            plan = {c: int(d) for c, d in out.items() if d}
            bad_outside = [c for c in plan if c not in uni]   # 名單外：價格不在切片內，直接記違規
            plan = {c: d for c, d in plan.items() if c in uni}
        else:
            vprev = m.vwap.iloc[i - 1]
            illiquid = {c for c in shares if not (vprev.get(c, np.nan) > 0)}      # 前一日無成交（停牌／下市中）
            plan = make_orders(out, shares, cash, pc.to_dict(), sp, frozen=event_sids, illiquid=illiquid)
        for c in [c for c, d in plan.items() if d > 0 and c in legacy]:
            logs.append(f"{T.date()} {c} 已剔出股池 → 不可加碼（原計畫 {plan[c]:+d} 張）")
            plan.pop(c)
        # 股數變動當日：官方公式用未調整前收，宣告的 target_weight 會被放大 mult 倍 → 只允許出清（w=0 與價格無關）
        # 純現金除息不擋：反推權重仍精確還原張數，宣告權重只被股息殖利率放大一點
        skipped = [c for c in plan if c in event_sids and int(shares.get(c, 0) // LOT) + plan[c] > 0]
        for c in skipped:
            logs.append(f"{T.date()} {c} 當日公司行動 → 移到 no_trade_decisions（原計畫 {plan[c]:+d} 張）")
        plan = {c: d for c, d in plan.items() if c not in event_sids}

        # 3. D-Plan：計畫張數 → decisions.target_weight → 官方公式重算委託
        cur_lots = {c: int(shares.get(c, 0) // LOT) for c in plan}
        decisions = weights_for_lots({c: cur_lots[c] + d for c, d in plan.items()}, prev_nav, pc_raw.to_dict())
        orders = official_orders(decisions, shares, prev_nav, pc_raw.to_dict())
        if orders != plan:
            logs.append(f"{T.date()} 官方公式與計畫張數不符：{ {c: (plan.get(c), orders.get(c)) for c in set(plan) | set(orders) if plan.get(c) != orders.get(c)} }")
        pre_issues = pretrade_check(shares, cash, orders, pc.to_dict(), uni, sp) if orders else []
        net_flow = sum(d * LOT * pc_raw[c] for c, d in orders.items())       # posture 用（前收估）
        if hook is not None:   # 每日管線空跑用：交易前狀態、決策權重、官方公式委託
            hook(dict(T=T, day_no=k, universe=list(universe), shares_pre=dict(shares), cash_pre=cash,
                      prev_nav=prev_nav, pc_raw=pc_raw.to_dict(), decisions=decisions, orders=dict(orders),
                      events=[(r.sid, r.mult, r.cash, r.kind if stock_div_deferred else "") for r in ev_by_day.get(T, pd.DataFrame()).itertuples()
                              if not (spo_no_comp and r.kind == "tse_spo")],
                      vwap=vw.to_dict(), close=ct.to_dict(), strategy=strategy))

        # C13：賣超 → 整份 D-Plan 拒收（視同未繳交）
        oversell = [c for c, d in orders.items() if d < 0 and -d * LOT > shares.get(c, 0) + 1e-6]
        rejected = bool(oversell)
        if rejected:
            logs.append(f"{T.date()} C13 賣超 {oversell} → 整份 D-Plan 拒收")
            orders = {}

        new_sh = dict(shares)
        new_cash, bv, sv = cash, 0.0, 0.0
        for c, d in orders.items():
            px = vw.get(c)
            if not (px and px > 0):                      # 指南 ⑥：當日無成交價 → 委託不成交
                logs.append(f"{T.date()} {c} 無成交價 → 委託 {d:+d} 張未成交")
                continue
            val = abs(d) * LOT * px
            if d > 0:
                bv += val
                new_cash -= val
            else:
                sv += val
                new_cash += val
            new_sh[c] = new_sh.get(c, 0) + d * LOT
            trades.append((T, c, d, px))
        cost = trade_cost(bv, sv)
        new_cash -= cost
        new_sh = {c: s for c, s in new_sh.items() if s > 1e-6}

        # 4. 結算
        # 規劃時（前日收盤、前日淨值）就已超限的加碼才算「加碼造成」；其餘超限皆為價格波動（5 日寬限）
        planned_over = {c for c, d in orders.items() if d > 0 and
                        (shares.get(c, 0) + d * LOT) * pc_raw[c] / prev_nav > (lim.tsmc_max if c == "2330" else lim.single_max)}
        if BUY_RULE == "close":   # 1028 平台實測：有買進的檔，交易後以當日收盤、當日淨值 > 上限 → 全日作廢
            nav_t = sum(s * ct[c] for c, s in new_sh.items()) + new_cash
            planned_over = {c for c, d in orders.items() if d > 0 and c in new_sh and
                            new_sh[c] * ct[c] / nav_t > (lim.tsmc_max if c == "2330" else lim.single_max)}
        st = judge(new_sh, new_cash, ct.to_dict(), planned_over, uni, drift, lim)
        viol = list(st.violations) + [f"outside_universe_order({c})" for c in bad_outside] +             (["dplan_rejected_C13(未繳交)"] if rejected else [])
        if viol:
            warnings += 1
            logs.append(f"{T.date()} 警告#{warnings}：{'; '.join(viol)} → 當日交易作廢")
            st = judge(shares, cash, ct.to_dict(), set(), uni, drift, lim)   # 前一日組合
            cost, bv, sv = 0.0, 0.0, 0.0
            trades = [t for t in trades if t[0] != T]
            if warnings >= lim.max_warnings and dq is None:
                dq = f"{T.date()} 警告滿 {lim.max_warnings} 次"
        else:
            shares, cash = new_sh, new_cash
        drift = st.drift_over

        # 6. Active Share
        as_min, as_etf = (np.nan, "")
        if etfs:
            as_min, as_etf = active_share_min(st.weights, etfs, lim.as_top_n)
            as_streak = as_streak + 1 if as_min < lim.active_share_min else 0
            if as_streak >= lim.as_consecutive_days and as_breach is None:
                as_breach = f"{T.date()} AS 連 {as_streak} 日 < 20%（vs {as_etf}）"

        w = st.weights
        rows.append(dict(date=T, nav=st.nav, cash=st.cash, cash_ratio=st.cash / st.nav,
                         n=len(w), max_w=max((v for c, v in w.items() if c != "2330"), default=0),
                         tsmc_w=w.get("2330", 0.0), turnover=(bv + sv) / st.nav, cost=cost,
                         warn=bool(viol), viol="; ".join(viol), pre_issues="; ".join(pre_issues),
                         as_min=as_min, as_etf=as_etf, accrued_div=accrued,
                         net_flow=net_flow / prev_nav, skipped_event="; ".join(skipped)))

    daily = pd.DataFrame(rows).set_index("date")
    last_close = close_ff.iloc[idx[-1]]
    deferred_val = float(sum(q * last_close.get(c, 0.0) for c, q in accrued_sh.items()))
    final = float(daily["nav"].iloc[-1] + accrued + deferred_val)
    tr = pd.DataFrame(trades, columns=["date", "sid", "lots", "px"])
    return Result(daily, final, accrued, warnings, dq, as_breach, tr, logs, n_err)
