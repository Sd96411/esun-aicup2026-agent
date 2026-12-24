"""D-Plan 本地驗證器：官方 JSON schema v4.3（docs/1013update/D-Plan.schema_v4.3.json）＋指南 v4.3 條文。

對應指南「提交前自我檢查」：
  1 引用鏈完整        2 委託＝官方公式、千股倍數     3 委託與 posture 一致（方向、現金區間）
  4 成交後 20–30 檔、權重不超限、現金 0–25%         5 主題一致性（無法程式化，略）
  6 funding_for 缺口真的存在                         7 昨日持股覆蓋完整、不重複
  8 檔名＝D-Plan_<team_id>_<trade_date>.json
另含：頂層欄位、ID 流水號（從 1、連續、無前導零）、時間格式、ticker 4 碼、列舉值、C13 賣超。
用法：verify(doc, shares, prev_nav, prev_close, cash, universe, path) → list[str]（空＝通過）
     portfolio=False 時略過「20–30 檔／現金 0–25%／現金區間」等需完整持股的檢查（給官方範例自測用）
自測：python -X utf8 verify_dplan_local.py → 官方正例 042 應 0 錯、反例 043 應抓到孤兒決策／股數不符／姿態反向
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from rules import LOT, TSMC, official_orders

TOP = ["schema_version", "doc_type", "team_id", "trade_date", "sources", "observations", "market_view",
       "inferences", "decisions", "no_trade_decisions", "orders", "agent_metadata"]
AUTH = {"twse", "tpex", "taifex", "mops", "fininst", "media", "vendor", "other"}
TIME = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?\+08:00$")
SCHEMA = Path(__file__).resolve().parent.parent / "docs" / "1013update" / "D-Plan.schema_v4.3.json"


def schema_errors(doc: dict) -> list[str]:
    """官方 JSON schema（draft 2020-12）。format（uri）不檢。schema 屬主辦單位、未隨附；找不到檔案就只跑本地規則。"""
    if not SCHEMA.exists():
        return []
    import jsonschema
    v = jsonschema.Draft202012Validator(json.loads(SCHEMA.read_text(encoding="utf-8")))
    return [f"schema：{'/'.join(map(str, e.absolute_path)) or '(root)'} {e.message[:160]}" for e in v.iter_errors(doc)]


def _seq(items, key, prefix, errs):
    ids = [x.get(key) for x in items]
    want = [f"{prefix}{i}" for i in range(1, len(ids) + 1)]
    if ids != want:
        errs.append(f"{key} 必須是 {prefix}1..{prefix}{len(ids)} 連續且無前導零：{ids[:5]}…")
    return set(ids)


def verify(doc: dict, shares: dict, prev_nav: float, prev_close: dict, cash: float,
           universe: set[str], path: Path | None = None, portfolio: bool = True) -> list[str]:
    E: list[str] = schema_errors(doc)
    if [k for k in doc if k != "_NOTE"] != TOP:
        E.append(f"頂層欄位不符：{list(doc.keys())}")
    if not re.fullmatch(r"4\.\d+", str(doc.get("schema_version"))) or doc.get("doc_type") != "D-Plan":
        E.append("schema_version/doc_type 錯")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(doc.get("trade_date"))):
        E.append("trade_date 格式錯")
    # 8 檔名
    if path is not None:
        want = f"D-Plan_{doc['team_id']}_{doc['trade_date']}.json"
        if Path(path).name != want or not re.fullmatch(r"[A-Za-z0-9_\-.]+", Path(path).name):
            E.append(f"檔名應為 {want}")
    S = _seq(doc["sources"], "source_id", "S", E)
    O = _seq(doc["observations"], "obs_id", "O", E)
    I = _seq(doc["inferences"], "inf_id", "I", E)
    D = _seq(doc["decisions"], "decision_id", "D", E)
    for s in doc["sources"]:
        if s["authority"] not in AUTH:
            E.append(f"{s['source_id']} authority 不合法")
        if not TIME.match(s["content_as_of"]):
            E.append(f"{s['source_id']} content_as_of 時間格式錯")
    # 1 引用鏈
    for o in doc["observations"]:
        if not o["source_ref"] or not set(o["source_ref"]) <= S:
            E.append(f"{o['obs_id']} source_ref 斷裂")
        if not all(isinstance(v, (int, float)) for v in o["values"].values()):
            E.append(f"{o['obs_id']} values 只能放數字")
    mv = doc["market_view"]
    if not set(mv["basis_refs"]) <= O:
        E.append("market_view.basis_refs 斷裂")
    if mv["regime"] not in {"risk_on", "neutral", "risk_off"} or mv["stance"] not in {"aggressive", "neutral", "defensive"}:
        E.append("regime/stance 列舉值錯")
    for x in doc["inferences"]:
        if not x["premise_refs"] or not set(x["premise_refs"]) <= O:
            E.append(f"{x['inf_id']} premise_refs 斷裂")
    for x in doc["decisions"]:
        if not x["inference_refs"] or not set(x["inference_refs"]) <= I:
            E.append(f"{x['decision_id']} inference_refs 斷裂或空")
        if x["action"] not in {"BUY", "ADD", "TRIM", "SELL_ALL"}:
            E.append(f"{x['decision_id']} action 錯")
        cap = 0.25 if x["ticker"] == TSMC else 0.10
        if not (0 <= x["target_weight"] <= cap):
            E.append(f"{x['decision_id']} target_weight {x['target_weight']} 超出 0–{cap}")
        acts = {d["decision_id"]: d["action"] for d in doc["decisions"]}
        for f in x.get("funding_for", []):
            if acts.get(f) not in {"BUY", "ADD"}:
                E.append(f"{x['decision_id']} funding_for 必須指向同日 BUY/ADD 決策（{f}）")
    for x in doc["no_trade_decisions"]:
        if not x["reason_refs"] or not set(x["reason_refs"]) <= I:
            E.append(f"no_trade {x['ticker']} reason_refs 斷裂")
    for x in doc["orders"]:
        if x["decision_ref"] not in D:
            E.append(f"order {x['ticker']} decision_ref 斷裂")
    # ticker
    for x in doc["decisions"] + doc["no_trade_decisions"] + doc["orders"]:
        if not re.fullmatch(r"\d{4}", x["ticker"]):
            E.append(f"ticker 必須 4 碼數字：{x['ticker']}")
    # 7 覆蓋
    held = {c for c, s in shares.items() if s >= 1}
    dec_t = [x["ticker"] for x in doc["decisions"]]
    nt_t = [x["ticker"] for x in doc["no_trade_decisions"]]
    if len(dec_t) != len(set(dec_t)) or len(nt_t) != len(set(nt_t)) or set(dec_t) & set(nt_t):
        E.append("decisions / no_trade 有重複或兩邊都寫")
    miss = held - set(dec_t) - set(nt_t)
    if miss:
        E.append(f"昨日持股未交代：{sorted(miss)}")
    for x in doc["decisions"]:
        cur = shares.get(x["ticker"], 0)
        if x["action"] == "BUY" and cur >= LOT:
            E.append(f"{x['ticker']} 已持有卻標 BUY")
        if x["action"] in {"ADD", "TRIM", "SELL_ALL"} and cur < LOT:
            E.append(f"{x['ticker']} 未持有卻標 {x['action']}")
    # 2 官方公式
    tw = {x["ticker"]: x["target_weight"] for x in doc["decisions"]}
    want = official_orders(tw, shares, prev_nav, prev_close)
    got = {}
    for x in doc["orders"]:
        if x["shares"] % LOT or x["shares"] <= 0:
            E.append(f"order {x['ticker']} 股數非千股倍數")
        got[x["ticker"]] = (x["shares"] // LOT) * (1 if x["side"] == "BUY" else -1)
    if got != want:
        E.append(f"orders 與官方公式不符：{ {k: (got.get(k), want.get(k)) for k in set(got) | set(want) if got.get(k) != want.get(k)} }")
    # C13 賣超
    for c, q in got.items():
        if q < 0 and -q * LOT > shares.get(c, 0) + 1e-6:
            E.append(f"C13 賣超 {c}")
    # 3 posture
    flow = sum(q * LOT * prev_close[c] for c, q in got.items())
    cost = sum(abs(q) * LOT * prev_close[c] * 0.0045 for c, q in got.items())
    intent = mv["posture"]["net_exposure_intent"]
    ok = {"increase": flow > 0, "reduce": flow < 0, "hold": abs(flow) <= 0.02 * prev_nav}.get(intent, False)
    if not ok:
        E.append(f"posture {intent} 與委託淨額 {flow / prev_nav:+.2%} 不符")
    post = dict(shares)
    for c, q in got.items():
        post[c] = post.get(c, 0) + q * LOT
    post = {c: s for c, s in post.items() if s > 1e-6}
    est_cash = cash - flow - cost
    nav = sum(s * prev_close[c] for c, s in post.items()) + est_cash
    lo, hi = mv["posture"]["target_cash_pct_range"]
    if portfolio and not (lo <= est_cash / nav <= hi):
        E.append(f"估計委託後現金比 {est_cash / nav:.2%} 不在宣告區間 [{lo}, {hi}]")
    # 4 成交後限制（前日收盤估）。單檔上限只檢當日加碼的個股（1005：規劃時合規、之後漂移超限有 5 日寬限）
    if portfolio and not (20 <= len(post) <= 30):
        E.append(f"委託後持股 {len(post)} 檔，不在 20–30")
    if portfolio and not (0 <= est_cash / nav <= 0.25):
        E.append(f"委託後現金比 {est_cash / nav:.2%} 超出 0–25%")
    for c, s in post.items():
        cap = 0.25 if c == TSMC else 0.10
        if got.get(c, 0) > 0 and s * prev_close[c] / nav > cap:
            E.append(f"{c} 當日加碼後權重 {s * prev_close[c] / nav:.2%} 超限")
        if c not in universe and got.get(c, 0) > 0:
            E.append(f"買進名單外 {c}")
    # 6 funding_for 缺口（若有標記）
    fund = [x for x in doc["decisions"] if x.get("funding_for")]
    if fund and portfolio:
        f_sell = sum(-got.get(x["ticker"], 0) * LOT * prev_close[x["ticker"]] for x in fund)
        if (est_cash - f_sell) / nav >= lo:
            E.append("funding_for 標記的賣出拿掉後現金仍不低於下限 → 缺口不存在")
    # 時間
    md = doc["agent_metadata"]
    for k in ("run_started_at", "run_completed_at"):
        if not TIME.match(md.get(k, "")):
            E.append(f"agent_metadata.{k} 格式錯")
    if md.get("run_completed_at", "") < md.get("run_started_at", ""):
        E.append("run_completed_at 早於 run_started_at")
    return E


if __name__ == "__main__":
    # 官方範例自測：需自行把主辦單位的範例檔放進 docs/1013update/（未隨附）
    d = SCHEMA.parent
    if not d.exists():
        raise SystemExit("找不到 docs/1013update/（主辦單位文件未隨附），略過範例自測")
    ctx = dict(shares={"2330": 17000, "2317": 100000, "2412": 50000}, prev_nav=102_000_000,
               prev_close={"2330": 1480, "2891": 42.5, "2454": 1250, "2317": 250, "2412": 130},
               cash=8_000_000, universe={"2330", "2891", "2454", "2317", "2412"})
    for f in ["D-Plan_TEAM_042_2026-10-28.json", "D-Plan_TEAM_043_2026-10-28.json"]:
        doc = json.loads((d / f).read_text(encoding="utf-8"))
        errs = verify(doc, path=d / f, portfolio=False, **ctx)
        print(f, "→", "通過" if not errs else f"{len(errs)} 錯")
        for e in errs:
            print("   ", e)
