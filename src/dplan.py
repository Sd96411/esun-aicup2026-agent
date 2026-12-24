"""D-Plan v4.3 產生器（docs/1013update/D-Plan_撰寫指南_v4.3.md、D-Plan.schema_v4.3.json）。

輸入都是程式算好的結構化結果；文字欄位（statement / logic / counter_evidence）由模板產生，
之後可由 LLM 改寫成自然語句，但**不可改動任何 id、引用、數字、target_weight 或 orders**（改寫後要重跑 verify）。
委託一律由 rules.official_orders 從 decisions.target_weight 算出（指南 ⑥ 不可手調）。
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from rules import LOT, TSMC, official_orders

TZ = timezone(timedelta(hours=8))
SRC = Path(__file__).resolve().parent


def ts(dt: datetime) -> str:
    return dt.astimezone(TZ).isoformat(timespec="seconds")


def code_version() -> str:
    """src/*.py 內容雜湊前 12 碼（指南 ⑦：參數與模板都算程式碼）。"""
    h = hashlib.sha256()
    for f in sorted(SRC.glob("*.py")):
        h.update(f.read_bytes())
    return "sha256:" + h.hexdigest()[:12]


def _pct(v):
    return "—" if v is None or pd.isna(v) else f"{v * 100:+.1f}%"


def _num(v, scale=100, nd=1):
    """JSON 數值：NaN → 0.0（審查 #5：NaN 不是合法 JSON number）。"""
    return 0.0 if v is None or pd.isna(v) else round(float(v) * scale, nd)


def build(team_id: str, trade_date: str, shares: dict[str, float], prev_nav: float, cash: float,
          prev_close: dict[str, float], decisions_w: dict[str, float], ft: pd.DataFrame, role: dict[str, str],
          market: dict, prev_date: str, rev_asof: str, run_started: datetime, run_completed: datetime,
          names: dict[str, str] | None = None, model: tuple[str, str] = ("other", "rule-template-v1"),
          fetched_at: datetime | None = None) -> dict:
    """decisions_w：要調整的代號 → 目標權重（0＝出清）；未列出的既有持股＝不動。"""
    names = names or {}
    nm = lambda c: f"{c}{names.get(c, '')}"
    held = {c for c, s in shares.items() if s >= 1}
    comp4 = "score" in ft.columns
    fa = ts(fetched_at or run_started)
    sources = [
        dict(source_id="S1", authority="vendor", name="FinLab 資料庫：上市櫃個股日收盤價、成交量、市值（源自證交所／櫃買中心）",
             url="https://ai.finlab.tw/database", content_as_of=f"{prev_date}T18:30:00+08:00", fetched_at=fa),
        dict(source_id="S2", authority="vendor", name="FinLab 資料庫：月營收（源自公開資訊觀測站）",
             url="https://ai.finlab.tw/database", content_as_of=f"{rev_asof}T18:00:00+08:00", fetched_at=fa),
    ]
    if comp4:   # 外資持股、集保、融資融券（籌碼）
        sources.append(dict(source_id="S3", authority="vendor",
                            name="FinLab 資料庫：外資持股比率、集保股東人數、融資融券餘額（源自證交所／集保結算所）",
                            url="https://ai.finlab.tw/database", content_as_of=f"{prev_date}T18:30:00+08:00", fetched_at=fa))
    obs, inf = [], []

    def add_obs(src, statement, values, topic="stock_factor"):
        oid = f"O{len(obs) + 1}"
        obs.append(dict(obs_id=oid, source_ref=src, topic=topic, statement=statement, values=values))
        return oid

    def add_inf(prem, logic, counter=None, conclusion=None):
        iid = f"I{len(inf) + 1}"
        x = dict(inf_id=iid, premise_refs=prem, logic=logic, counter_evidence=counter)
        if conclusion:
            x["conclusion"] = conclusion
        inf.append(x)
        return iid

    # ② 市場級事實
    o_mkt = add_obs(["S1"], f"0050 前日收盤 {market['c0050']:.2f}，20 日報酬 {_pct(market['r20'])}，"
                            f"相對 60 日均線 {_pct(market['vs_ma60'])}",
                    {"close_0050": round(market["c0050"], 2), "ret20_pct": round(market["r20"] * 100, 2),
                     "vs_ma60_pct": round(market["vs_ma60"] * 100, 2)}, topic="tw_market")
    o_brd = add_obs(["S1"], f"股池 150 檔 60 日報酬中位數 {_pct(market['breadth'])}",
                    {"universe_mom60_median_pct": round(market["breadth"] * 100, 2)}, topic="tw_market")

    # ③ market_view（姿態由委託推得，保證一致）
    tickers = sorted(held | set(decisions_w))
    orders_lots = official_orders(decisions_w, shares, prev_nav, prev_close)
    flow = sum(d * LOT * prev_close[c] for c, d in orders_lots.items())
    cost = sum(abs(d) * LOT * prev_close[c] * 0.0045 for c, d in orders_lots.items())
    est_cash = (cash - flow - cost) / prev_nav
    intent = "hold" if abs(flow) <= 0.02 * prev_nav else ("increase" if flow > 0 else "reduce")
    if market["vs_ma60"] > 0 and market["r20"] > 0:
        regime = "risk_on"
    elif market["vs_ma60"] < 0 and market["r20"] < 0:
        regime = "risk_off"
    else:
        regime = "neutral"
    stance = {"increase": "aggressive", "reduce": "defensive"}.get(intent, "neutral")
    lo, hi = max(0.0, est_cash - 0.03), min(0.249, est_cash + 0.03)   # 審查 #6：schema 上限 0.25（原夾 0.20）
    hi = max(hi, min(est_cash + 0.001, 0.25))
    market_view = dict(
        basis_refs=[o_mkt, o_brd], regime=regime, stance=stance,
        logic=(f"0050 相對 60 日均線 {_pct(market['vs_ma60'])}、20 日 {_pct(market['r20'])}，研判 {regime}。"
               f"本 ETF 不做擇時，曝險由選股與持股規則決定；今日委託以前日收盤估算淨{'買' if flow >= 0 else '賣'}"
               f" {abs(flow) / prev_nav:.1%} 淨值，故淨曝險意圖為 {intent}。"),
        posture=dict(net_exposure_intent=intent, target_cash_pct_range=[round(lo, 4), round(hi, 4)]),
        counter_evidence="若 0050 跌破 60 日均線且 20 日報酬轉負，視為 risk_off（本策略仍不擇時，僅記錄）")

    # ②④ 個股事實與推論
    tsmc_inf = None
    inf_of = {}
    for c in tickers:
        r = ft.loc[c] if c in ft.index else None
        if r is None or pd.isna(r.rev3v12) or pd.isna(r.get("rev3v12_raw", r.rev3v12)):
            o = add_obs(["S1"], f"{nm(c)} 前日收盤 {prev_close[c]:.2f}；無完整營收資料",
                        {"close": round(prev_close[c], 2)})
            inf_of[c] = add_inf([o], f"{nm(c)} 缺營收資料，不列入選股名單", None)
            continue
        if comp4:
            o = add_obs(["S1", "S2", "S3"],
                        f"{nm(c)} 五因子合成分數第 {r.rev_pct * 100:.0f} 百分位：營收動能 {r.rev3v12_raw:.3f}、"
                        f"營收年增 {_pct(r.yoy) if 'yoy' in r and pd.notna(r.yoy) else '—'}、"
                        f"60 日報酬 {_pct(r.mom60)}、距一年高點第 {_num(r.near_pct, nd=0):.0f} 百分位、"
                        f"籌碼分數 {'—' if pd.isna(r.core5) else f'{r.core5 * 100:.0f}'}",
                        {"score_pctile": _num(r.rev_pct), "rev3v12": _num(r.rev3v12_raw, 1, 4),
                         "mom60_pct": _num(r.mom60, nd=2), "near_high_pctile": _num(r.near_pct),
                         "core5_pctile": _num(r.core5),
                         "rev_yoy_pct": round(float(r.yoy) * 100, 2) if "yoy" in r and pd.notna(r.yoy) else 0.0,
                         "close": round(prev_close[c], 2)})
        else:
            o = add_obs(["S1", "S2"],
                        f"{nm(c)} 近 3 個月營收 / 近 12 個月均值 {r.rev3v12:.3f}（股池第 {r.rev_pct * 100:.0f} 百分位），"
                        f"60 日報酬 {_pct(r.mom60)}（第 {r.mom_pct * 100:.0f} 百分位）",
                        {"rev3v12": round(float(r.rev3v12), 4), "rev3v12_pctile": round(float(r.rev_pct) * 100, 1),
                         "mom60_pct": round(float(r.mom60) * 100, 2), "mom60_pctile": round(float(r.mom_pct) * 100, 1),
                         "close": round(prev_close[c], 2)})
        rl = role.get(c)
        w_now = shares.get(c, 0) * prev_close[c] / prev_nav
        tw_c = decisions_w.get(c)
        drift = ""            # 維護日：權重偏離目標（漲超內部上限／跌離目標）才調整，寫明真正原因
        if tw_c is not None and tw_c > 0 and c in held:
            if w_now > tw_c + 0.001:
                drift = f"目前權重 {w_now:.1%} 已高於目標 {tw_c:.1%}（內部上限 9.5%、官方 10%），減碼回目標以免加碼日超限。"
            elif w_now < tw_c - 0.001:
                drift = f"目前權重 {w_now:.1%} 低於目標 {tw_c:.1%}，以閒置現金補回目標。"
        if comp4:
            sp_ = r.rev_pct * 100
            if c == TSMC:
                inf_of[c] = add_inf([o, o_mkt], drift + "台積電為台股權值核心，作為組合 beta 核心持有約 20%（上限 25%，留漂移緩衝）。",
                                    "單一個股集中風險；權重低於大盤權重，台積電大漲時會落後大盤", "台積電維持約 20% 權值核心")
            elif rl == "core":
                inf_of[c] = add_inf([o], drift + f"營收動能、營收年增、股價動能、貼近一年高點與籌碼五項等權合成分數居第 {sp_:.0f} 百分位，"
                                         f"屬「營收成長獲股價確認」的主題核心持股；依合成分數取前 10 檔，每檔約 9.5%。",
                                    "財報若不如營收所示，股價可能回吐", "列為核心持股，目標約 9.5%")
            elif rl == "fill":
                inf_of[c] = add_inf([o], drift + f"合成分數第 {sp_:.0f} 百分位，排序次於核心 10 檔，以剩餘資金小幅持有。", None, "小幅持有")
            elif rl == "stub":
                inf_of[c] = add_inf([o], "持股檔數須介於 20–30 檔；以每張價值最低、近期有成交的名單內個股補足檔數，"
                                         "對組合影響低於 0.5% 淨值。", None, "持有 1 張補足檔數")
            elif c not in decisions_w:                 # 審查 #4：今日未下單（維護日續抱）→ 推論不可寫出清
                inf_of[c] = add_inf([o], f"合成分數第 {sp_:.0f} 百分位；今日非換股調整日且未觸及風控門檻，暫維持既有部位。",
                                    None, "暫維持既有部位")
            elif sp_ <= 100 / 3:
                inf_of[c] = add_inf([o], f"合成分數降到第 {sp_:.0f} 百分位（後 1/3），依排除規則出清。", None, "出清")
            else:
                inf_of[c] = add_inf([o], f"合成分數第 {sp_:.0f} 百分位，排序落在持有名額之外，讓位給排序較前的標的。", None, "減碼或出清")
            continue
        if c == TSMC:
            tsmc_inf = add_inf([o, o_mkt], f"台積電為台股權值核心，作為組合 beta 核心持有約 20%（上限 25%，留漂移緩衝）。",
                               "單一個股集中風險；權重低於大盤權重，台積電大漲時會落後大盤")
            inf_of[c] = tsmc_inf
        elif rl == "core":
            inf_of[c] = add_inf([o], f"營收動能位於前 1/3 且股價動能過半，屬「營收成長獲股價確認」，"
                                     f"為本 ETF 主題核心持股；依營收動能排序取前 8 檔，每檔約 9.5%。",
                                "財報若不如營收所示，股價可能回吐")
        elif rl == "fill":
            inf_of[c] = add_inf([o], "營收動能排序次於核心 8 檔，以剩餘資金小幅持有，維持主題曝險並分散。", None)
        elif rl == "stub":
            inf_of[c] = add_inf([o], "持股檔數須介於 20–30 檔；以每張價值最低、近期有成交的名單內個股補足檔數，"
                                     "對組合影響低於 0.5% 淨值。", None)
        elif r.rev_pct <= 1 / 3 and r.mom_pct >= 2 / 3:
            inf_of[c] = add_inf([o], "營收動能後 1/3 但股價動能前 1/3，屬「沒有營收支撐的漲幅」；"
                                     "財報季常見修正，依排除規則出清。", "若財報意外轉佳可能續漲")
        elif r.rev_pct >= 2 / 3 and r.mom_pct >= 0.5:
            inf_of[c] = add_inf([o], f"仍屬「營收前 1/3 且股價動能過半」確認組，但營收動能排序落在持有名額之外，"
                                     f"讓位給排序較前的標的。", None)
        else:
            why = []
            if r.rev_pct < 2 / 3:
                why.append(f"營收動能降到第 {r.rev_pct * 100:.0f} 百分位（門檻 67）")
            if r.mom_pct < 0.5:
                why.append(f"股價動能降到第 {r.mom_pct * 100:.0f} 百分位（門檻 50）")
            inf_of[c] = add_inf([o], "已不符合「營收前 1/3 且股價動能過半」：" + "、".join(why) + "，依規則調整。", None)

    # ⑤ decisions / no_trade
    decisions, no_trade = [], []
    did = {}
    for c in tickers:
        d = orders_lots.get(c, 0)
        cur = int(shares.get(c, 0) // LOT)
        if c in decisions_w and d != 0:
            tw = decisions_w[c]
            action = "SELL_ALL" if cur + d == 0 else ("BUY" if cur == 0 else ("ADD" if d > 0 else "TRIM"))
            did[c] = f"D{len(decisions) + 1}"
            tw_ = round(0.0 if action == "SELL_ALL" else tw, 6)
            cap = 0.25 if c == TSMC else 0.10
            decisions.append(dict(decision_id=did[c], ticker=c, action=action, target_weight=tw_,
                                  inference_refs=[inf_of[c]],
                                  risk_check=(f"目標權重 {tw_:.1%}，低於個股上限 {cap:.0%}（以前日收盤與前日淨值規劃）"
                                              if action != "SELL_ALL" else "出清，不影響個股上限")))
        elif c in held:
            w_now = shares[c] * prev_close[c] / prev_nav
            no_trade.append(dict(ticker=c, reason_refs=[inf_of[c]],
                                 reason=f"目前權重 {w_now:.1%}，非調整日或仍在持有名單內，維持不動"))
    # 只保留被引用到的推論與事實？——指南要求下層引用上層，未被引用的上層項目不違規，保留以便閱讀

    # ⑥ orders：用 decisions 中「實際寫出的 target_weight」重算一次（四捨五入後仍要一致）
    tw_final = {x["ticker"]: x["target_weight"] for x in decisions}
    final = official_orders(tw_final, shares, prev_nav, prev_close)
    def _deriv(c, q):
        tgt = int(tw_final[c] * prev_nav / prev_close[c] // LOT) * LOT
        cur = int(shares.get(c, 0))
        return (f"floor({tw_final[c]:g}×{prev_nav:,.0f}/{prev_close[c]:g}/1000)×1000 = {tgt:,}；"
                f"現持 {cur:,} → {'BUY' if q > 0 else 'SELL'} {abs(q) * LOT:,}")
    orders = [dict(ticker=c, side="BUY" if q > 0 else "SELL", shares=abs(q) * LOT, decision_ref=did[c],
                   derivation_detail=_deriv(c, q)) for c, q in sorted(final.items())]

    return {
        "schema_version": "4.3", "doc_type": "D-Plan", "team_id": team_id, "trade_date": trade_date,
        "sources": sources, "observations": obs, "market_view": market_view, "inferences": inf,
        "decisions": decisions, "no_trade_decisions": no_trade, "orders": orders,
        "agent_metadata": dict(model_provider=model[0], model_version=model[1], run_started_at=ts(run_started),
                               run_completed_at=ts(run_completed), code_version=code_version()),
    }


def filename(team_id: str, trade_date: str) -> str:
    return f"D-Plan_{team_id}_{trade_date}.json"


def save(doc: dict, out_dir: Path) -> Path:
    p = Path(out_dir) / filename(doc["team_id"], doc["trade_date"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return p
