"""月營收「可得性」：每一筆（股票、營收月份）在哪一天之後才能用（公司實際公布日），回測與實盤共用。

來源與優先序（同一筆取第一個有的）：
  1. 公開資訊觀測站快照（實盤）：data/mops_rev/<抓取日>_<sii|otc>_<民國年>_<月>.csv，可得日＝抓取日
  2. TEJ 月營收盈餘（2018 起歷史）：data/tej/avsale.csv 的 annd（營收發布日）
  3. FinLab 月營收（全歷史）：index＝申報期限日 → 可得日＝期限日（保守）
營收數值以 FinLab／TEJ 為準（兩者 99.6% 一致），快照只補最新月份。
決策日 asof 可用＝可得日 <= asof（asof 是 T−1；T−1 晚上到 T 08:55 前公布的不用，保守）。
"""
from __future__ import annotations

import io
import re
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MOPS_DIR = ROOT / "data" / "mops_rev"
TEJ_CSV = ROOT / "data" / "tej" / "avsale.csv"
MOPS_URL = "https://mopsov.twse.com.tw/nas/t21/{mkt}/t21sc03_{roc}_{m}_0.html"   # 0＝國內公司


# ---------------------------------------------------------------- 公開資訊觀測站
def fetch_mops(year: int, month: int, mkt: str) -> pd.DataFrame:
    """抓某月營收彙總頁（已公布的公司才會出現）。回傳 sid, rev（千元）, rev_ly（千元）。"""
    import requests
    r = requests.get(MOPS_URL.format(mkt=mkt, roc=year - 1911, m=month), timeout=30,
                     headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    r.encoding = "big5"
    rows = []
    for t in pd.read_html(io.StringIO(r.text)):
        cols = ["".join(map(str, c)).replace(" ", "") if isinstance(c, tuple) else str(c).replace(" ", "") for c in t.columns]
        t.columns = cols
        sid_c = next((c for c in cols if "公司代號" in c), None)
        cur_c = next((c for c in cols if "當月營收" in c and "去年" not in c), None)
        ly_c = next((c for c in cols if "去年當月營收" in c), None)
        if not (sid_c and cur_c and ly_c):
            continue
        for s, v, ly in zip(t[sid_c], t[cur_c], t[ly_c]):
            s = str(s).strip()
            if re.fullmatch(r"\d{4}", s):
                rows.append((s, pd.to_numeric(v, errors="coerce"), pd.to_numeric(ly, errors="coerce")))
    df = pd.DataFrame(rows, columns=["sid", "rev", "rev_ly"]).dropna(subset=["rev"])
    return df.drop_duplicates("sid", keep="last")


def snapshot_mops(today: date | None = None, months_back: int = 2) -> list[Path]:
    """抓最近 months_back 個營收月份（上市＋上櫃）存快照。每天收盤後跑一次。"""
    today = today or datetime.now().date()
    MOPS_DIR.mkdir(parents=True, exist_ok=True)
    out, errs = [], []
    p = pd.Period(today, "M")
    for k in range(1, months_back + 1):
        ym = p - k
        for mkt in ("sii", "otc"):
            try:                                   # 審查 #14：每頁獨立容錯（月初當月頁可能還不存在）
                df = fetch_mops(ym.year, ym.month, mkt)
            except Exception as e:  # noqa: BLE001
                errs.append(f"{ym}-{mkt}: {e!r}")
                continue
            if len(df) == 0:
                continue                           # 空表不寫，免得覆寫
            f = MOPS_DIR / f"{today:%Y%m%d}_{mkt}_{ym.year}_{ym.month:02d}.csv"
            df.to_csv(f, index=False, encoding="utf-8-sig")
            out.append(f)
    if errs and not out:
        raise RuntimeError("；".join(errs))
    return out


def _mops_long() -> pd.DataFrame:
    rows = []
    for f in sorted(MOPS_DIR.glob("*.csv")):
        m = re.match(r"(\d{8})_(sii|otc)_(\d{4})_(\d{2})\.csv", f.name)
        if not m:
            continue
        d = pd.read_csv(f, dtype={"sid": str})
        d["avail"] = pd.Timestamp(m.group(1))
        d["ym"] = pd.Timestamp(int(m.group(3)), int(m.group(4)), 1)
        rows.append(d[["sid", "ym", "rev", "avail"]])
    if not rows:
        return pd.DataFrame(columns=["sid", "ym", "rev", "avail"])
    d = pd.concat(rows).sort_values("avail")
    return d.drop_duplicates(["sid", "ym"], keep="first")          # 第一次看到的日子＝可得日


# ---------------------------------------------------------------- 合併
def build_long(fl_rev: pd.DataFrame) -> pd.DataFrame:
    """fl_rev：FinLab 月營收寬表（index＝申報期限日）。回傳 sid, ym, rev, avail。"""
    fl = fl_rev.stack().rename("rev").reset_index()
    fl.columns = ["deadline", "sid", "rev"]
    fl["sid"] = fl["sid"].astype(str)
    fl["ym"] = (fl["deadline"].dt.to_period("M") - 1).dt.to_timestamp()
    fl = fl.rename(columns={"deadline": "avail"})[["sid", "ym", "rev", "avail"]]
    parts = []
    mops = _mops_long()
    if len(mops):
        parts.append(mops.assign(src=0))
    if TEJ_CSV.exists():
        tej = pd.read_csv(TEJ_CSV, dtype={"sid": str}, parse_dates=["ym", "annd"]).dropna(subset=["annd"])
        parts.append(tej.rename(columns={"annd": "avail"})[["sid", "ym", "rev", "avail"]].assign(src=1))
    parts.append(fl.assign(src=2))
    d = pd.concat(parts, ignore_index=True).sort_values(["sid", "ym", "src"])
    best = d.drop_duplicates(["sid", "ym"], keep="first").copy()
    # 數值以 FinLab/TEJ 為準（MOPS 快照只決定可得日）
    val = d[d.src > 0].drop_duplicates(["sid", "ym"], keep="first").set_index(["sid", "ym"])["rev"]
    key = pd.MultiIndex.from_frame(best[["sid", "ym"]])
    best["rev"] = np.where(key.isin(val.index), val.reindex(key).values, best["rev"].values)
    # 審查 #3：可得日＝TEJ 實際發布日（真值）；沒有 TEJ 才取 min(MOPS 第一次看到, FinLab 期限日)。
    # 原版 MOPS 優先 → 晚抓的快照把已公布月份推遲；但不能全取 min：晚申報公司的 FinLab 期限日早於真實發布日（前視）
    tej_av = d[d.src == 1].drop_duplicates(["sid", "ym"]).set_index(["sid", "ym"])["avail"]
    mn = d[d.src != 1].groupby(["sid", "ym"])["avail"].min()
    best["avail"] = tej_av.reindex(key).fillna(mn.reindex(key)).values
    return best[["sid", "ym", "rev", "avail"]].reset_index(drop=True)


class Availability:
    """月 × 股票 的營收與可得日面板，提供 asof 當下的 rev3v12。"""

    def __init__(self, long: pd.DataFrame):
        self.rev = long.pivot(index="ym", columns="sid", values="rev").sort_index()
        self.avail = long.pivot(index="ym", columns="sid", values="avail").reindex(self.rev.index)

    def rev3v12(self, universe: list[str], asof) -> pd.Series:
        """asof（含）以前已公布的月份中，每檔自己的最近 3 個月平均 ÷ 最近 12 個月平均。"""
        asof = pd.Timestamp(asof)
        cols = [c for c in universe if c in self.rev.columns]
        r = self.rev[cols].where(self.avail[cols] <= asof)
        r = r[r.index <= asof]
        out = {}
        for c in cols:
            s = r[c].dropna()
            if len(s) >= 12:
                out[c] = s.iloc[-3:].mean() / s.iloc[-12:].mean()
        return pd.Series(out, dtype=float).reindex(universe)

    def yoy(self, universe: list[str], asof) -> pd.Series:
        """asof 時可用的最新單月營收 ÷ 去年同月營收 − 1（限制在 −100%～+500%；隊友 10/18 消融報告的第五因子）。"""
        asof = pd.Timestamp(asof)
        cols = [c for c in universe if c in self.rev.columns]
        r = self.rev[cols].where(self.avail[cols] <= asof)
        r = r[r.index <= asof]
        out = {}
        for c in cols:
            s = r[c].dropna()
            if len(s):
                last = s.index[-1]
                prev = self.rev[c].get(last - pd.DateOffset(years=1))
                if prev is not None and pd.notna(prev) and prev > 0:
                    out[c] = min(max(s.iloc[-1] / prev - 1, -1.0), 5.0)
        return pd.Series(out, dtype=float).reindex(universe)

    def latest_month(self, universe: list[str], asof) -> pd.Series:
        """每檔 asof 時可用的最新營收月份（D-Plan 敘述用）。"""
        asof = pd.Timestamp(asof)
        cols = [c for c in universe if c in self.rev.columns]
        ok = (self.avail[cols] <= asof) & self.rev[cols].notna()
        return ok.apply(lambda s: s[s].index.max() if s.any() else pd.NaT).reindex(universe)
