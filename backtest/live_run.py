"""比賽期間單日實盤：官方資料包 → 抓資料 → comp4 決策 → D-Plan → 官方 schema＋本地驗證 → 存檔＋封存程式碼。

用法（T＝要繳交的交易日）：
  python -X utf8 live_run.py --datapack ops/datapack/<T>.json [--date T] [--no-refresh] [--day-no N]
輸出：ops/dplan/D-Plan_<team>_<T>.json、ops/dplan/<T>_summary.json、ops/archive/<code_version>.zip、ops/live_state.json
規則：驗證有錯 → 不寫正式 D-Plan（只寫 *_REJECTED.json），exit code 2。人只負責上傳，不得修改內容。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import json
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

B = Path(__file__).resolve().parent
ROOT = B.parent
sys.path.insert(0, str(ROOT / "src"))
import data  # noqa: E402
import strategies as S  # noqa: E402
import datapack  # noqa: E402
import dplan  # noqa: E402
import revenue  # noqa: E402
import crosscheck  # noqa: E402
from orders import SafeParams, make_orders  # noqa: E402
from rules import LOT, active_share_min, official_orders, weights_for_lots  # noqa: E402
from verify_dplan_local import verify  # noqa: E402

OPS = Path(os.environ.get("ESUN_OPS_DIR") or ROOT / "ops")   # 彩排用獨立目錄（帳本／state／D-Plan 全分開）
STATE = OPS / "live_state.json"
TZ = timezone(timedelta(hours=8))
FIRST_DAY = pd.Timestamp(os.environ.get("ESUN_FIRST_DAY", "2026-10-27"))   # 測試時可改，正式勿動
HOLIDAY_FILE = ROOT / "data" / "holidays_extra.txt"     # 颱風假等臨時休市：自動偵測寫入，也可手動加一行 YYYY-MM-DD
HOLIDAYS = {pd.Timestamp("2026-10-26")} | ({pd.Timestamp(x) for x in HOLIDAY_FILE.read_text().split()} if HOLIDAY_FILE.exists() else set())


def market_closed(d: pd.Timestamp) -> bool:
    """證交所＋櫃買當天都查無收盤＝臨時休市（颱風假）。查詢失敗回 False（保守：當作資料未到）。"""
    try:
        from crosscheck import official_close
        return len(official_close(d)) == 0
    except Exception:  # noqa: BLE001
        return False
LEDGER = OPS / "ledger.json"            # 自動模式的自記帳（官方資料包到了會對帳覆寫）
CODE_FILES = [*sorted((ROOT / "src").glob("*.py")),
              *[B / f for f in ("live_run.py", "strategies.py", "engine.py", "data.py", "seasonal.py", "windows.py")]]


def code_version() -> tuple[str, bytes]:
    h = hashlib.sha256()
    buf = {}
    for f in CODE_FILES:
        b = f.read_bytes()
        h.update(f.name.encode() + b)
        buf[f.relative_to(ROOT).as_posix()] = b
    ver = "sha256:" + h.hexdigest()[:12]
    return ver, buf


def archive(ver: str, buf: dict):
    (OPS / "archive").mkdir(parents=True, exist_ok=True)
    z = OPS / "archive" / f"{ver.replace(':', '_')}.zip"
    if not z.exists():
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
            for k, v in buf.items():
                f.writestr(k, v)
    return z


def next_trade_day(d: pd.Timestamp) -> pd.Timestamp:
    x = d + pd.offsets.BDay(1)
    while x in HOLIDAYS:
        x += pd.offsets.BDay(1)
    return x


def roll_ledger(m, team: str) -> dict:
    """自記帳推進到 FinLab 最新一天：每個交易日套用當日公司行動、以當日均價成交已存的 D-Plan 委託、收盤估值。"""
    import ledger as L
    from rules import INIT_CASH
    st = json.loads(LEDGER.read_text(encoding="utf-8")) if LEDGER.exists() else dict(
        date=None, shares={}, cash=float(INIT_CASH), accrued_div=0.0, accrued_shares={}, nav=float(INIT_CASH))
    for d in m.days:
        if d < FIRST_DAY or (st["date"] and d <= pd.Timestamp(st["date"])):
            continue
        f = OPS / "dplan" / dplan.filename(team, d.strftime("%Y-%m-%d"))
        orders = {}
        if f.exists():
            doc = json.loads(f.read_text(encoding="utf-8"))
            orders = {o["ticker"]: (o["shares"] // LOT) * (1 if o["side"] == "BUY" else -1) for o in doc["orders"]}
        ev = [(r.sid, r.mult, r.cash, r.kind) for r in m.events[m.events["date"] == d].itertuples() if r.kind != "tse_spo"]
        close_d = m.close.loc[:d].ffill().iloc[-1].to_dict()
        prev = json.loads(json.dumps(st, default=float))
        st, _ = L.apply_day(st, d.strftime("%Y-%m-%d"), orders, m.vwap.loc[d].to_dict(), close_d, ev)
        # 1028 平台規則：有買進的檔交易後權重（當日收盤）> 10%（台積 25%）→ 當日交易全部不成立
        over = [c for c, k in orders.items() if k > 0 and st["shares"].get(c, 0) * close_d.get(c, 0) / st["nav"] > (0.25 if c == "2330" else 0.10)]
        if over:
            st, _ = L.apply_day(prev, d.strftime("%Y-%m-%d"), {}, m.vwap.loc[d].to_dict(), close_d, ev)
            st["void_days"] = st.get("void_days", []) + [f"{d:%Y-%m-%d}:{','.join(over)}"]
        st["dplan_found"] = f.exists()
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(st, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return st


def ledger_datapack(st: dict, m, T: pd.Timestamp, team: str):
    """自記帳 → 與官方資料包相同介面（前日淨值＝可交易淨值：股數×收盤＋現金，不含應收）。"""
    asof = m.days[-1]
    close = m.close.loc[:asof].ffill().iloc[-1]
    shares = {c: int(v) for c, v in st["shares"].items() if v >= 1}
    nav = sum(v * close[c] for c, v in shares.items()) + st["cash"]
    return datapack.DataPack(trade_date=T.strftime("%Y-%m-%d"), as_of_date=st["date"], shares=shares, cash=float(st["cash"]),
                             prev_nav=float(nav), close={c: float(close[c]) for c in shares}), team


def official_overwrite(dp, m) -> list[str]:
    """官方資料包到了：與自記帳對帳，有差異就以官方覆寫自記帳。回傳差異清單。"""
    if not LEDGER.exists():
        st = None
        diffs = []
    else:
        st = json.loads(LEDGER.read_text(encoding="utf-8"))
        diffs = datapack.reconcile(dp, st["shares"], st["cash"]) if st.get("date") == dp.as_of_date else \
            [f"自記帳日期 {st.get('date')} ≠ 官方結算日 {dp.as_of_date}"]
    if dp.as_of_date and (st is None or diffs):
        new = dict(date=dp.as_of_date, shares={c: float(v) for c, v in dp.shares.items()}, cash=dp.cash,
                   accrued_div=dp.receivable_cash, accrued_shares={c: float(v) for c, v in dp.receivable_shares.items()},
                   nav=dp.prev_nav, source="official")
        LEDGER.write_text(json.dumps(new, ensure_ascii=False, indent=1), encoding="utf-8")
    return diffs


def day_no_of(T: pd.Timestamp, m=None) -> int:
    """審查 #15：已發生的日子數 FinLab 實際交易日（自動排除臨時休市），T 之前未發生的才用曆法＋HOLIDAYS。"""
    if m is None:
        d = pd.bdate_range(FIRST_DAY, T)
        return int(sum(1 for x in d if x not in HOLIDAYS))
    asof = m.days[-1]
    past = int(((m.days >= FIRST_DAY) & (m.days <= T)).sum())   # T 已在資料內（回溯測試）也算進去
    fut = [x for x in pd.bdate_range(max(asof + pd.Timedelta(days=1), FIRST_DAY), T) if x not in HOLIDAYS]
    return past + len(fut)


class LiveContext:
    """與 engine.Context 同介面：資料切到 T−1（FinLab 最新一天）為止。"""

    def __init__(self, m, T, universe, shares, cash, day_no, pc):
        self._m, self._i = m, len(m.days)
        self.date, self.asof = T, m.days[-1]
        self.universe, self.shares, self.cash = universe, dict(shares), cash
        self.day_no, self.n_days = day_no, 24
        self._pc = pc
        self.events_today, self.spo_soon = set(), set()

    def hist(self, name, lookback=None):
        df = getattr(self._m, name)
        return df if lookback is None else df.iloc[-lookback:]

    @property
    def prev_close(self):
        return self._pc

    def tradable(self, days=5):
        v = self._m.vwap.iloc[-days:]
        return [c for c in self.universe if c in v and v[c].notna().all()]

    @property
    def category(self):
        return self._m.category


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datapack", default=None, help="官方資料包；不給＝自動模式（用自記帳）")
    ap.add_argument("--team", default=None)
    ap.add_argument("--date", default=None)
    ap.add_argument("--day-no", type=int, default=None)
    ap.add_argument("--no-refresh", action="store_true")
    ap.add_argument("--no-mops", action="store_true")
    a = ap.parse_args(argv)
    started = datetime.now(TZ)
    notes = []
    if not a.no_mops:
        try:
            revenue.snapshot_mops(started.date())
        except Exception as e:  # noqa: BLE001
            notes.append(f"公開資訊觀測站營收快照失敗（改用 FinLab/TEJ）：{e!r}")
    try:                                                # 有新的 TEJ PRO 匯出就併入 data/tej/avsale.csv
        import tej_rev
        tej_rev.load_tej()
    except Exception as e:  # noqa: BLE001
        notes.append(f"⚠️ TEJ 匯出檔讀取失敗（不影響下單，少一個比對源）：{e!r}")
    if not a.no_refresh:
        from seasonal import load_extra
        load_extra(refresh=True)
        data.load_core5_raw(refresh=True)                              # 審查 #9：下載成功才覆寫快取
    m = data.load(refresh=not a.no_refresh)
    asof = m.days[-1]
    if a.datapack:                                     # 官方資料包模式：先對帳、以官方為準
        dp = datapack.load(Path(a.datapack))
        team = json.loads(Path(a.datapack).read_text(encoding="utf-8"))["team_id"]
        T = pd.Timestamp(a.date or dp.trade_date)
        if dp.as_of_date and asof < pd.Timestamp(dp.as_of_date):    # 下午就拿到資料包：FinLab 還沒更新 → 不用舊資料產單
            raise SystemExit(f"DATA_NOT_READY：資料包結算日 {dp.as_of_date}，FinLab 最新只到 {asof.date()}")
        if LEDGER.exists():                            # 審查 #10：先把自記帳推進到 asof 再對帳（否則日期必不同、假警報）
            roll_ledger(m, team)
        diffs = official_overwrite(dp, m)
        if diffs:
            notes.append("⚠️ 自記帳與官方結算不同，已以官方覆寫：" + "；".join(diffs[:6]))
        elif LEDGER.exists():
            notes.append("✅ 官方資料包與自記帳一致")
    else:                                              # 自動模式：自記帳推進到最新一天 → 產生下一個交易日
        team = a.team or os.environ.get("ESUN_TEAM_ID") or "TEAM_XXX"
        today = pd.Timestamp(started.date())
        if today.weekday() < 5 and today not in HOLIDAYS and started.hour >= 15 and asof < today and market_closed(today):
            HOLIDAY_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(HOLIDAY_FILE, "a") as f:
                f.write(f"{today:%Y-%m-%d}\n")
            HOLIDAYS.add(today)
            notes.append(f"🌀 {today.date()} 證交所／櫃買查無收盤，判定臨時休市（已記入 holidays_extra.txt）")
        if today.weekday() < 5 and today not in HOLIDAYS and started.hour >= 15 and asof < today and today >= FIRST_DAY:
            raise SystemExit(f"DATA_NOT_READY：FinLab 最新只到 {asof.date()}，今天 {today.date()} 的收盤資料還沒進來")
        st = roll_ledger(m, team)
        T = pd.Timestamp(a.date) if a.date else next_trade_day(asof)
        T = max(T, FIRST_DAY)
        dp, team = ledger_datapack(st, m, T, team)
        notes.append(f"🤖 自動模式：持股與淨值取自自記帳（{st['date'] or '開賽前全現金'}），官方資料包到了請傳給 bot 對帳")
    if asof >= T:
        raise SystemExit(f"資料最後一天 {asof.date()} 不早於交易日 {T.date()}：日期參數錯了")
    if dp.as_of_date and pd.Timestamp(dp.as_of_date) != asof:
        notes.append(f"⚠️ 資料包結算日 {dp.as_of_date} ≠ 資料最後一天 {asof.date()}（FinLab 可能尚未更新）")
    uni = [c for c in data.official_universe() if c in m.close]
    names = pd.read_csv(ROOT / "data" / "universe_150.csv", dtype=str).set_index("code")["name"].to_dict()
    pc_raw = m.close[uni].loc[:asof].ffill().iloc[-1].copy()
    for c, px in dp.close.items():              # 持股以資料包收盤為準
        pc_raw[c] = px
    # 當日公司行動（事前公告）：前收換算、股數變動股不建倉
    ev = m.events[m.events["date"] == T]
    pc = pc_raw.copy()
    event_sids = set()
    for r in ev.itertuples():
        if r.kind == "tse_spo":
            continue
        if abs(r.mult - 1) > 1e-9:
            event_sids.add(r.sid)
        if pd.notna(pc.get(r.sid)) and abs(r.mult - 1) > 1e-9:   # 審查 #7：純現金除息不換算（官方公式用原前收，換算後張數會超 10%）
            pc[r.sid] = (pc[r.sid] - r.cash) / r.mult
    day_no = a.day_no or day_no_of(T, m)
    st = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    strat = S.Comp4Live()
    strat._last = st.get("last_target")                 # 沒有＝第一次執行，decide 會重算目標
    strat.last_role = st.get("last_role")
    ctx = LiveContext(m, T, uni, dp.shares, dp.cash, day_no, pc)
    ctx.events_today = event_sids
    nxt = pd.bdate_range(T, periods=6)
    ctx.spo_soon = set(m.events[(m.events["kind"] == "tse_spo") & m.events["date"].isin(nxt)]["sid"])
    out = strat.decide(ctx)
    vprev = m.vwap.iloc[-1]
    illiquid = {c for c in dp.shares if not (vprev.get(c, np.nan) > 0)}
    plan = make_orders(out, dp.shares, dp.cash, pc.to_dict(), SafeParams(), frozen=event_sids, illiquid=illiquid) if out else {}
    plan = {c: d for c, d in plan.items() if c not in event_sids}
    cur = {c: int(dp.shares.get(c, 0) // LOT) for c in plan}
    decisions = weights_for_lots({c: cur[c] + d for c, d in plan.items()}, dp.prev_nav, pc_raw.to_dict())
    ft = S.Comp4Live.comp4_ft(m, uni, asof)
    c50 = m.close["0050"].loc[:asof].ffill()
    market = dict(c0050=float(c50.iloc[-1]), r20=float(c50.iloc[-1] / c50.iloc[-21] - 1),
                  vs_ma60=float(c50.iloc[-1] / c50.iloc[-60:].mean() - 1), breadth=float(ft["mom60"].median()))
    from seasonal import load_extra
    rev_asof = load_extra()["rev"].loc[:asof].index[-1].strftime("%Y-%m-%d")
    ver, buf = code_version()
    dplan.code_version = lambda: ver                      # D-Plan 記錄的版本＝實際封存的程式碼
    done = datetime.now(TZ)
    doc = dplan.build(team, T.strftime("%Y-%m-%d"), dp.shares, dp.prev_nav, dp.cash, pc_raw.to_dict(), decisions,
                      ft, strat.last_role or st.get("last_role") or {}, market, asof.strftime("%Y-%m-%d"), rev_asof,
                      started, done, names, fetched_at=started)
    (OPS / "dplan").mkdir(parents=True, exist_ok=True)
    fn = OPS / "dplan" / dplan.filename(team, T.strftime("%Y-%m-%d"))
    errs = verify(doc, dp.shares, dp.prev_nav, pc_raw.to_dict(), dp.cash, set(uni), fn)
    # 委託後 Active Share（前收估）
    got = {o["ticker"]: (o["shares"] // LOT) * (1 if o["side"] == "BUY" else -1) for o in doc["orders"]}
    post = dict(dp.shares)
    for c, q in got.items():
        post[c] = post.get(c, 0) + q * LOT
    flow = sum(q * LOT * pc_raw[c] for c, q in got.items())
    cash_after = dp.cash - flow - sum(abs(q) * LOT * pc_raw[c] * 0.0045 for c, q in got.items())
    nav_after = sum(s * pc_raw[c] for c, s in post.items() if s > 0) + cash_after
    w_after = {c: s * pc_raw[c] / nav_after for c, s in post.items() if s > 0}
    as_min, as_etf = active_share_min(w_after, data.etf_snapshot(m, asof), 15)
    if as_min < 0.20:
        errs.append(f"Active Share 預估 {as_min:.1%}（{as_etf}）低於 20% 安全線")
    # 資料雙來源交叉比對（持股＋今日委託）：收盤不一致擋單，營收不一致只警告
    chk = {c for c, s in post.items() if s > 0} | set(got)
    if chk:
        n2, e2 = crosscheck.check_prices(m.close.loc[:asof].iloc[-1], asof, chk)
        notes += n2
        errs += e2
        try:
            notes += crosscheck.check_revenue(load_extra()["rev"], chk)
        except Exception as e:  # noqa: BLE001
            notes.append(f"⚠️ 營收比對失敗：{e!r}")
    summary = dict(trade_date=T.strftime("%Y-%m-%d"), day_no=day_no, team=team, code_version=ver,
                   rebalance=day_no in strat.p.rebalance_days, n_orders=len(doc["orders"]),
                   buys=sum(1 for o in doc["orders"] if o["side"] == "BUY"), sells=sum(1 for o in doc["orders"] if o["side"] == "SELL"),
                   n_hold_after=sum(1 for s in post.values() if s >= LOT), cash_after=cash_after / nav_after,
                   active_share_min=as_min, as_etf=as_etf, errors=errs, notes=notes,
                   orders=[f"{o['side']} {o['ticker']} {names.get(o['ticker'], '')} {o['shares'] // LOT} 張" for o in doc["orders"]])
    if errs:
        rej = fn.with_name(fn.stem + "_REJECTED.json")
        rej.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        summary["file"] = str(rej)
    else:
        dplan.save(doc, fn.parent)
        summary["file"] = str(fn)
        z = archive(ver, buf)
        summary["archive"] = str(z)
        st.update(last_target=strat._last, last_role=strat.last_role, last_date=T.strftime("%Y-%m-%d"),
                  history={**st.get("history", {}), T.strftime("%Y-%m-%d"): ver})
        STATE.write_text(json.dumps(st, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    (OPS / "dplan" / f"{T:%Y-%m-%d}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "orders"}, ensure_ascii=False, default=str))
    return 2 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
