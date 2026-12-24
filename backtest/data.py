"""資料層：FinLab → 本地 pickle 快取。第一次跑會下載，之後讀快取（refresh=True 強制更新）。

產出 Market 物件：
  close, vwap, amount       日頻寬表（index=交易日, columns=代號）
  mv                        市值（元）
  market                    {代號: 'sii'|'otc'}（現況分類，歷史換市場者未處理）
  category                  {代號: 產業別}
  events                    公司行動：date, sid, mult(股數乘數), cash(每「舊股」帳外股息)
  etf_hold                  主動 ETF 持股：date, etf, sid, weight(小數)
"""
from __future__ import annotations

import os
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
CACHE.mkdir(exist_ok=True)
ENV_PATH = Path(os.environ.get("ESUN_ENV_FILE", ROOT.parent / ".env"))   # 放 FINLAB_API_TOKEN=...（.env 不進版控）
START = "2013-06-01"
OFFICIAL_DIR = ROOT.parent / "data"      # 官方文件解析出的 universe_150.csv、active_etf_list.csv
DATASET = Path(os.environ.get("ESUN_DATA_DIR", ROOT.parent / "dataset_csv"))   # export_dataset.py 匯出的 CSV


def _use_csv(cache_file: Path) -> bool:
    """ESUN_USE_CSV=1 強制讀 CSV；否則沒有快取、也沒有 FinLab token 時讀 CSV。"""
    if os.environ.get("ESUN_USE_CSV") == "1":
        return True
    has_token = bool(os.environ.get("FINLAB_API_TOKEN")) or ENV_PATH.exists()
    return (not cache_file.exists()) and (not has_token) and DATASET.exists()


def _wide(rel: str) -> pd.DataFrame:
    df = pd.read_csv(DATASET / rel, index_col=0, parse_dates=True)
    df.columns = df.columns.astype(str)
    return df


def load_csv() -> "Market":
    """從 dataset_csv/ 重建 Market（沒有 FinLab 帳號時用）。"""
    mt = pd.read_csv(DATASET / "market" / "market_type.csv", dtype=str).fillna("")
    ev = pd.read_csv(DATASET / "market" / "events.csv", dtype={"sid": str})
    ev["date"] = pd.to_datetime(ev["date"])
    eh = pd.read_csv(DATASET / "market" / "active_etf_holdings_finlab.csv", dtype={"etf": str, "sid": str})
    eh["date"] = pd.to_datetime(eh["date"])
    close = _wide("market/close.csv")
    return Market(close=close, vwap=_wide("market/vwap.csv").reindex_like(close),
                  amount=_wide("market/amount.csv").reindex_like(close), mv=_wide("market/mv.csv").reindex_like(close),
                  market={r.sid: r.market for r in mt.itertuples() if r.market in ("sii", "otc")},
                  category={r.sid: r.category for r in mt.itertuples()}, events=ev, etf_hold=eh)


def load_extra() -> dict:
    """月營收、投信買賣超、成交股數（seasonal.load_extra 的資料源）。"""
    f = CACHE / "extra.pkl"
    if _use_csv(f):
        return {k: _wide(f"extra/{k}.csv") for k in ["rev", "rev_ly", "sitc", "vol"]}
    return None


def load_core5_raw(refresh: bool = False) -> dict:
    """core5 原始表（src/factors_live.build 的輸入）。refresh：下載成功後才覆寫快取（審查 #9：不先刪）。"""
    f = CACHE / "core5_raw.pkl"
    if _use_csv(f):
        return dict(rev=_wide("extra/rev.csv"), fhold=_wide("core5/fhold.csv"), holders=_wide("core5/holders.csv"),
                    short=_wide("core5/short.csv"), margin=_wide("core5/margin.csv"))
    if refresh or not f.exists():
        _login()
        sys.path.insert(0, str(ROOT.parent / "src"))
        import factors_live as FL
        raw = {k: pd.DataFrame(v) for k, v in FL.fetch_raw().items()}
        with open(f, "wb") as fh:
            pickle.dump(raw, fh)
        return raw
    with open(f, "rb") as fh:
        return pickle.load(fh)


def _login():
    import finlab
    if os.environ.get("FINLAB_API_TOKEN"):
        finlab.login(os.environ["FINLAB_API_TOKEN"])
        return
    if not ENV_PATH.exists():
        sys.exit("[FATAL] 請設環境變數 FINLAB_API_TOKEN，或在專案根目錄 .env 放 FINLAB_API_TOKEN=...；沒有 token 就設 ESUN_USE_CSV=1 讀 dataset_csv")
    for line in ENV_PATH.read_text(encoding="utf-8-sig").splitlines():
        if "=" in line and line.split("=", 1)[0].strip() in ("FINLAB_TOKEN", "FINLAB_API_TOKEN"):
            tok = line.split("=", 1)[1].strip().strip('"').strip("'")
            os.environ["FINLAB_API_TOKEN"] = tok
            finlab.login(tok)
            return
    sys.exit(f"[FATAL] {ENV_PATH} 找不到 FINLAB_TOKEN")


def _sid(s) -> str:
    return str(s).split(" ")[0].rstrip("*")


@dataclass
class Market:
    close: pd.DataFrame
    vwap: pd.DataFrame
    amount: pd.DataFrame
    mv: pd.DataFrame
    market: dict
    category: dict
    events: pd.DataFrame
    etf_hold: pd.DataFrame

    @property
    def days(self) -> pd.DatetimeIndex:
        return self.close.index


def _events(data) -> pd.DataFrame:
    """把四類公司行動統一成 (date, sid, mult, cash)。

    近似處理（log 在 kind 欄，持有時引擎會記錄）：
      上市「權息」混合：FinLab 只有權值+息值合計，拆不開 → 全視為配股（mult=前收/參考價）
      上市「權」：可能含現增除權（實際上不會白拿股票）→ 仍視為配股，標 tse_rights
      減資：mult＝前收/參考價、不退現金（以參考價計價值守恆）
    """
    rows = []
    t = pd.DataFrame(data.get("dividend_tse"))
    for r in t.itertuples(index=False):
        pre, ref = r.除權息前收盤價, r.除權息參考價
        if not (pre and ref and pre > 0 and ref > 0):
            continue
        kind = r.權息
        if kind == "息":
            rows.append((r.date, _sid(r.stock_id), 1.0, float(pre - ref), "tse_cash"))
        else:
            rows.append((r.date, _sid(r.stock_id), float(pre / ref), 0.0,
                         "tse_mixed" if kind == "權息" else "tse_rights"))
    o = pd.DataFrame(data.get("dividend_otc"))
    for r in o.itertuples(index=False):
        cash = float(r.現金股利 or 0)
        mult = 1 + float(r.每千股無償配股 or 0) / 1000
        if cash > 0 or mult > 1:
            rows.append((r.date, _sid(r.stock_id), mult, cash, "otc_div"))
    for tb, pre_c, ref_c in [("par_value_change_tse", "停止買賣前收盤價格", "恢復買賣參考價"),
                             ("par_value_change_otc", "最後交易日之收盤價格", "恢復買賣開始日參考價"),
                             ("capital_reduction_tse", "停止買賣前收盤價格", "恢復買賣參考價"),
                             ("capital_reduction_otc", "最後交易之收盤價格", "減資恢復買賣開始日參考價格")]:
        x = pd.DataFrame(data.get(tb))
        for r in x.itertuples(index=False):
            pre, ref = getattr(r, pre_c), getattr(r, ref_c)
            if pre and ref and pre > 0 and ref > 0:
                rows.append((r.date, _sid(r.stock_id), float(pre / ref), 0.0, tb))
    es = pd.DataFrame(data.get("etf_split"))       # 0050 等 ETF 分割（基準用）
    for r in es.itertuples(index=False):
        ratio = float(getattr(r, "_5") or 0)          # 分割(反分割)比率
        if ratio > 0 and pd.notna(r.恢復買賣日期):
            mult = ratio                              # FinLab 比率欄已是股數乘數（反分割 <1）
            rows.append((r.恢復買賣日期, _sid(r.stock_id), mult, 0.0, "etf_split"))
    ev = pd.DataFrame(rows, columns=["date", "sid", "mult", "cash", "kind"])
    ev["date"] = pd.to_datetime(ev["date"])
    # 上市「權」拆出現金增資除權（股東要付錢認購；比賽中無法認購 → 不一定有補償）
    da = pd.DataFrame(data.get("dividend_announcement"))
    da["sid"] = da["stock_id"].map(_sid)
    da["date"] = pd.to_datetime(da["除權交易日"])
    spo = da[(da["現金增資認股比率(%)"].fillna(0) > 0) &
             ((da["盈餘轉增資配股(元/股)"].fillna(0) + da["法定盈餘公積、資本公積轉增資配股(元/股)"].fillna(0)) == 0)]
    key = set(zip(spo["sid"], spo["date"]))
    is_spo = [(k == "tse_rights") and ((s_, d_) in key) for k, s_, d_ in zip(ev["kind"], ev["sid"], ev["date"])]
    ev.loc[is_spo, "kind"] = "tse_spo"
    return ev.drop_duplicates(["date", "sid", "kind"]).sort_values("date").reset_index(drop=True)


def _future_events(data, last: pd.Timestamp) -> pd.DataFrame:
    """除權息預告表中 > last 的事件（審查 #2）。現金：mult=1、cash=每股現金；配股：mult=1+配股元/面額。
    只有現增（無配股）→ tse_spo（股數不變）。減資／面額變更沒有預告表，停牌期間 tradable() 本來就排除。"""
    da = pd.DataFrame(data.get("dividend_announcement"))
    if da.empty:
        return pd.DataFrame(columns=["date", "sid", "mult", "cash", "kind"])
    da["sid"] = da["stock_id"].map(_sid)
    num = lambda c: pd.to_numeric(da[c], errors="coerce").fillna(0.0)
    par = pd.to_numeric(da["普通股每股面額"].astype(str).str.extract(r"([\d.]+)")[0], errors="coerce").fillna(10.0)
    cash = num("盈餘分配之股東現金股利(元/股)") + num("法定盈餘公積、資本公積發放之現金(元/股)")
    stock = num("盈餘轉增資配股(元/股)") + num("法定盈餘公積、資本公積轉增資配股(元/股)")
    spo = num("現金增資認股比率(%)")
    rows = []
    dx, dr = pd.to_datetime(da["除息交易日"], errors="coerce"), pd.to_datetime(da["除權交易日"], errors="coerce")
    for i in range(len(da)):
        if pd.notna(dx.iat[i]) and dx.iat[i] > last and cash.iat[i] > 0:
            rows.append((dx.iat[i], da["sid"].iat[i], 1.0, float(cash.iat[i]), "ann_cash"))
        if pd.notna(dr.iat[i]) and dr.iat[i] > last:
            if stock.iat[i] > 0:
                rows.append((dr.iat[i], da["sid"].iat[i], 1 + float(stock.iat[i]) / float(par.iat[i]), 0.0, "ann_stock"))
            elif spo.iat[i] > 0:
                rows.append((dr.iat[i], da["sid"].iat[i], 1.0, 0.0, "tse_spo"))
    return pd.DataFrame(rows, columns=["date", "sid", "mult", "cash", "kind"])


def load(refresh: bool = False) -> Market:
    f = CACHE / "market.pkl"
    if _use_csv(f) and not refresh:
        return load_csv()
    if f.exists() and not refresh:
        with open(f, "rb") as fh:
            return Market(**pickle.load(fh))
    _login()
    from finlab import data

    def wide(name):
        df = pd.DataFrame(data.get(name))
        df.index = pd.to_datetime(df.index)
        return df.loc[START:]

    close = wide("price:收盤價")
    amount = wide("price:成交金額").reindex_like(close)
    volume = wide("price:成交股數").reindex_like(close)
    vwap = (amount / volume.where(volume > 0)).where(volume > 0)
    mv = wide("etl:market_value").reindex(close.index).ffill(limit=5)

    sc = pd.DataFrame(data.get("security_categories"))
    sc["sid"] = sc["stock_id"].map(_sid)
    market = {r.sid: r.market for r in sc.itertuples() if r.market in ("sii", "otc")}
    category = {r.sid: r.category for r in sc.itertuples()}

    h = pd.DataFrame(data.get("tw_active_etf_holdings_daily"))
    etf = pd.DataFrame({"date": pd.to_datetime(h["date"]), "etf": h["symbol"].astype(str),
                        "sid": h["constituent_id"].astype(str), "weight": h["weight"].astype(float) / 100})

    ev = _events(data)
    # 事件日落在休市日（颱風假）→ 對齊到之後第一個交易日，否則引擎會漏掉
    # 審查 #2：最後一天之後的事件原樣保留（實盤 T 日的除權息要靠它），並補上預告表的未來除權息
    last = close.index[-1]
    past = ev[ev["date"] <= last].copy()
    pos = close.index.searchsorted(past["date"])
    past["date"] = close.index[pos]
    ev = pd.concat([past, ev[ev["date"] > last], _future_events(data, last)], ignore_index=True)
    is_ann = ev["kind"].str.startswith("ann_")      # 同一天同一檔已有實際事件 → 丟掉預告
    real = set(zip(ev.loc[~is_ann, "date"], ev.loc[~is_ann, "sid"]))
    dup = is_ann & pd.Series([(d_, s_) in real for d_, s_ in zip(ev["date"], ev["sid"])], index=ev.index)
    ev = ev[~dup].drop_duplicates(["date", "sid", "kind"]).sort_values("date").reset_index(drop=True)
    m = Market(close=close, vwap=vwap, amount=amount, mv=mv, market=market,
               category=category, events=ev, etf_hold=etf)
    with open(f, "wb") as fh:
        pickle.dump(vars(m), fh)
    return m


def build_universe(m: Market, base_date, n_sii: int = 100, n_otc: int = 50) -> list[str]:
    """(七) 基準日上市市值前 100 + 上櫃市值前 50。base_date 取該日（或之前最近交易日）。"""
    row = m.mv.loc[:pd.Timestamp(base_date)].iloc[-1].dropna()
    row = row[row > 0]
    s = row[[c for c in row.index if m.market.get(c) == "sii"]].nlargest(n_sii)
    o = row[[c for c in row.index if m.market.get(c) == "otc"]].nlargest(n_otc)
    return list(s.index) + list(o.index)


def official_universe() -> list[str]:
    """主辦方公布的 150 檔（docs/個股清單150檔_v1.pdf → data/universe_150.csv）。"""
    return pd.read_csv(OFFICIAL_DIR / "universe_150.csv", dtype=str)["code"].tolist()


def official_etfs() -> set[str]:
    """註2：2026/9/11 證交所主動型 ETF 列表（30 檔）。"""
    f = OFFICIAL_DIR / "active_etf_list.csv"
    return set(pd.read_csv(f, dtype=str)["code"]) if f.exists() else set()


def pit_universe(m: Market, start) -> list[str]:
    """歷史視窗的股池：比照 2026/7 底 → 10/26 開賽，取開賽月往前 3 個月的月底。"""
    base = (pd.Timestamp(start).to_period("M") - 3).to_timestamp(how="end")
    return build_universe(m, base)


def etf_snapshot(m: Market, date=None) -> dict[str, dict[str, float]]:
    """主動 ETF 持股：date 之前最近一天；歷史上沒有資料就用最早一天當代理（已知限制）。"""
    h = m.etf_hold
    scraped = OFFICIAL_DIR / "active_etf_holdings.csv"     # scrape_active_etf.py 補的 12 檔（MoneyDJ）
    if scraped.exists():
        s = pd.read_csv(scraped, dtype={"etf": str, "sid": str}, parse_dates=["date"])
        s = s[["date", "etf", "sid", "weight"]]
        # 同一 (date, etf) 兩邊都有 → 用 FinLab；MoneyDJ 只補 FinLab 沒有的日子與 ETF（10/10 起 30 檔每日全抓）
        have = set(zip(h["date"], h["etf"]))
        s = s[[(d, e) not in have for d, e in zip(s["date"], s["etf"])]]
        h = pd.concat([h, s], ignore_index=True)
    h = h[~h["sid"].str.contains(r"\.TF|\*", regex=True)]   # 期貨等非個股不算「持股個股」
    off = official_etfs()
    if off:                                  # 只比官方列表內的 ETF（FinLab 30 檔中只有 18 檔有持股資料）
        h = h[h["etf"].isin(off)]
    if date is not None:
        prior = h[h["date"] <= pd.Timestamp(date)]
        h = prior if len(prior) else h[h["date"] == h["date"].min()]
    out: dict[str, dict[str, float]] = {}
    for etf, g in h.sort_values("date").groupby("etf", observed=True):
        last = g[g["date"] == g["date"].max()]
        out[etf] = dict(zip(last["sid"], last["weight"]))
    return out


if __name__ == "__main__":
    m = load(refresh="--refresh" in sys.argv)
    print(m.close.shape, m.close.index[0].date(), "~", m.close.index[-1].date())
    print("events", len(m.events), m.events["kind"].value_counts().to_dict())
    u = build_universe(m, "2026-07-31")
    print("universe 2026-07-31:", len(u), u[:10], "...", u[-5:])
    print("etf", sorted(etf_snapshot(m).keys()))
    print("vwap NaN ratio in universe (last 250d):",
          float(m.vwap[u].iloc[-250:].isna().mean().mean()))
