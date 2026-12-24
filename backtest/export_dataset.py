"""把回測用到的 FinLab 資料匯出成 CSV（給沒有 FinLab 帳號的隊友重現回測或自建系統）。

欄位只保留：2013/10~2026/10 每月 PIT 股池的聯集＋官方 150 檔＋0050＋30 檔主動 ETF（約 408 檔）。
因為歷年進過股池的股票都在集合內，用這份市值重建任一時點的「上市前 100＋上櫃前 50」結果與全市場相同。
用法：python -X utf8 export_dataset.py → ../dataset_csv/（含 README_DATA.md、manifest.csv）
"""
import hashlib
import pickle
from pathlib import Path

import pandas as pd

import data

B = Path(__file__).resolve().parent
OUT = B.parent / "dataset_csv"


def cols_union(m) -> list[str]:
    cols = set()
    for p in pd.period_range("2013-10", m.days[-1].strftime("%Y-%m"), freq="M"):
        cols |= set(data.pit_universe(m, p.to_timestamp()))
    cols |= set(data.official_universe()) | {"0050"}
    cols |= set(pd.read_csv(B.parent / "data" / "active_etf_list.csv", dtype=str).code)
    return [c for c in sorted(cols) if c in m.close.columns]


def main():
    m = data.load()
    cols = cols_union(m)
    rows = []

    def put(rel, df, note, index=True):
        p = OUT / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=index, encoding="utf-8")
        h = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
        rng = ""
        if index and isinstance(df.index, pd.DatetimeIndex) and len(df):
            rng = f"{df.index.min().date()} ~ {df.index.max().date()}"
        rows.append(dict(file=rel, rows=len(df), cols=df.shape[1], date_range=rng, sha256_12=h, note=note))
        print(f"{rel:28s} {df.shape} {rng}")

    W = lambda df: pd.DataFrame(df).reindex(columns=cols).rename_axis("date")
    put("market/close.csv", W(m.close), "收盤價（元，未還原）")
    put("market/vwap.csv", W(m.vwap), "當日成交均價＝成交金額÷成交股數；無量為空")
    put("market/amount.csv", W(m.amount), "成交金額（元）")
    put("market/mv.csv", W(m.mv), "市值（元，etl:market_value，ffill ≤5 日）")
    put("market/market_type.csv", pd.DataFrame({"sid": cols, "market": [m.market.get(c, "") for c in cols],
                                                "category": [m.category.get(c, "") for c in cols]}), "市場別（sii=上市、otc=上櫃，現況）、產業別", index=False)
    ev = m.events[m.events.sid.isin(cols)].copy()
    ev["date"] = ev["date"].dt.strftime("%Y-%m-%d")
    put("market/events.csv", ev, "公司行動：date 生效日（已對齊交易日）、mult 股數乘數、cash 每舊股現金股息（元）、kind 類別", index=False)
    eh = m.etf_hold.copy()
    eh["date"] = pd.to_datetime(eh["date"]).dt.strftime("%Y-%m-%d")
    put("market/active_etf_holdings_finlab.csv", eh, "主動 ETF 持股（FinLab，2026-09-19 起 18 檔；weight 為小數）", index=False)

    ex = pickle.load(open(data.CACHE / "extra.pkl", "rb"))
    put("extra/rev.csv", W(ex["rev"]), "月營收（千元）；索引＝法定公布期限日（每月 10 日或順延），<= T−1 視為已公布")
    put("extra/rev_ly.csv", W(ex["rev_ly"]), "去年同月營收（千元），索引同上")
    put("extra/sitc.csv", W(ex["sitc"]), "投信買賣超股數")
    put("extra/vol.csv", W(ex["vol"]), "成交股數")

    c5 = pickle.load(open(data.CACHE / "core5_raw.pkl", "rb"))
    put("core5/fhold.csv", W(c5["fhold"]), "外資及陸資持股比率（%），日頻")
    put("core5/holders.csv", W(c5["holders"]), "集保總人數（etl:inventory:全部人數），週頻，索引＝資料日")
    put("core5/short.csv", W(c5["short"]), "融券今日餘額（張）")
    put("core5/margin.csv", W(c5["margin"]), "融資今日餘額（張）")

    us = pickle.load(open(data.CACHE / "us_close.pkl", "rb"))
    put("us/us_adj_close.csv", us["us"].rename_axis("date"), "美股還原收盤（leadlag.py 對應表用到的個股）")
    put("us/world_close.csv", pd.DataFrame(us["wclose"]).rename_axis("date"), "全球指數收盤（^TWII、^N225、^KS11、^IXIC…）")
    put("us/world_open.csv", pd.DataFrame(us["wopen"]).rename_axis("date"), "全球指數開盤")

    man = pd.DataFrame(rows)
    man.to_csv(OUT / "manifest.csv", index=False, encoding="utf-8-sig")
    md = ["# dataset_csv 資料字典", "",
          f"來源：FinLab（匯出 {pd.Timestamp.now():%Y-%m-%d}，資料至 {m.days[-1].date()}）＋自建欄位。",
          "**FinLab 為付費授權資料，僅供隊伍內部重現回測，請勿再轉散布。**", "",
          f"股票欄位：{len(cols)} 檔（每月 PIT 股池聯集＋官方 150 檔＋0050＋主動 ETF）。寬表 index＝日期、columns＝股票代號（字串，保留前導 0）。", "",
          "| 檔案 | 列 | 欄 | 期間 | 說明 |", "|---|---|---|---|---|"]
    md += [f"| {r['file']} | {r['rows']} | {r['cols']} | {r['date_range']} | {r['note']} |" for r in rows]
    md += ["", "## 回測慣例（重要）", "",
           "- 決策在 T−1 晚上（或 T 日 08:55 前），只能用 <= T−1 的資料；成交價＝T 日 vwap；估值＝T 日 close。",
           "- 月營收索引是法定期限日，不是實際公布日（多數公司更早公布；data/revenue_announce_mops.csv 有 29 檔的實際日期時間）。",
           "- core5 因子定義與延遲見 src/factors_live.py（營收類額外延 21 交易日、集保延 5 日，全部再延 1 日）。",
           "- 公司行動：kind=tse_spo 是現金增資除權，回測預設「比賽無法認購、不補償」（股數不變）。",
           "- 官方 150 檔與主動 ETF 清單：data/universe_150.csv、data/active_etf_list.csv；MoneyDJ 補的主動 ETF 持股：data/active_etf_holdings.csv。"]
    (OUT / "README_DATA.md").write_text("\n".join(md), encoding="utf-8")
    print(f"→ {OUT}  共 {len(rows)} 檔")


if __name__ == "__main__":
    main()
