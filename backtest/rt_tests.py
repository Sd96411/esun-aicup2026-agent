"""對抗審查修正的單元測試（副本）。python -X utf8 rt_tests.py"""
import os
import sys
import tempfile
from pathlib import Path
B = Path(__file__).resolve().parent
sys.path.insert(0, str(B.parent / "src")); sys.path.insert(0, str(B))
import pandas as pd
import data, revenue, dplan
import strategies as S
from rules import LOT
from seasonal import load_extra

ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg)
m = data.load(refresh=False)
asof = m.days[-1]

# #3 可得日：8、9 月不再全部是 10/20
lg = revenue.build_long(load_extra()["rev"])
x = lg[(lg.ym == "2026-08-01")]
ok((x.avail == "2026-10-20").mean() < 0.05, f"#3 8 月營收可得日=10/20 的比例 {(x.avail == '2026-10-20').mean():.1%}（修前 83%）")
av = revenue.Availability(lg)
uni = [c for c in data.official_universe() if c in m.close]
lm = av.latest_month(uni, pd.Timestamp("2026-10-15"))
ok((lm == pd.Timestamp("2026-09-01")).mean() > 0.9, f"#3 asof=10/15 用到 9 月營收的比例 {(lm == pd.Timestamp('2026-09-01')).mean():.0%}（修前退回 7 月）")
# 晚申報不前視：TEJ 發布日晚於期限日的，可得日＝TEJ 發布日
tej = pd.read_csv(revenue.TEJ_CSV, dtype={"sid": str}, parse_dates=["ym", "annd"]).dropna(subset=["annd"])
late = tej[tej.annd > (tej.ym + pd.offsets.MonthBegin(1) + pd.Timedelta(days=11))].head(200)
mg = late.merge(lg, on=["sid", "ym"])
ok(len(mg) > 0 and (mg.avail >= mg.annd).all(), f"#3 晚申報 {len(mg)} 筆可得日皆 ≥ TEJ 實際發布日（不前視）")

# #2 未來事件保留
fut = m.events[m.events.date > asof]
ok(len(fut) > 0, f"#2 asof 之後的事件 {len(fut)} 筆（修前 0）：{fut.kind.value_counts().to_dict()}")

# #15 day_no 用實際交易日（10/09 補假休市）
os.environ["ESUN_FIRST_DAY"] = "2026-10-08"
import importlib, live_run
importlib.reload(live_run)
ok(live_run.day_no_of(pd.Timestamp("2026-10-22"), m) == 10, f"#15 FIRST=10/08、T=10/22 → 第 {live_run.day_no_of(pd.Timestamp('2026-10-22'), m)} 日（舊算法 {live_run.day_no_of(pd.Timestamp('2026-10-22'))}）")
os.environ.pop("ESUN_FIRST_DAY")

# #5 NaN 防護
ok(dplan._pct(float("nan")) == "—" and dplan._num(float("nan")) == 0.0, "#5 _pct/_num 處理 NaN")


# #4 維護日自我修復
class Ctx:
    def __init__(self, shares, cash, pc, uni):
        self.shares, self.cash, self.prev_close, self.universe = shares, cash, pd.Series(pc), uni
        self.events_today, self.spo_soon, self.day_no = set(), set(), 12

    def tradable(self):
        return list(self.universe)


st = S.Comp4Live()
codes = [f"{1000 + i}" for i in range(22)]
st._last = {c: (0.095 if i < 10 else 0.002) for i, c in enumerate(codes)}
pc = {c: 100.0 for c in codes + ["9999"]}
full = {c: (0.095 if i < 10 else 0.002) * 1e9 / 100 for i, c in enumerate(codes)}
ok(st.maintain(Ctx(full, 0.04e9, pc, codes)) is None, "#4 正常持倉 → 維護日零交易（不變）")
miss = dict(full); miss.pop(codes[0]); miss["9999"] = 0.095e9 / 100        # 換股沒執行：舊股還在、新核心沒買
ok(st.maintain(Ctx(miss, 0.04e9, pc, codes + ["9999"])) is not None, "#4 第 11 日沒執行（核心缺、舊股未出清）→ 自動補做")

# #1 bot：已送出判斷
import tg_dplan_bot as BOT
with tempfile.TemporaryDirectory() as d:
    BOT.OPS = Path(d); (Path(d) / "dplan").mkdir()
    (Path(d) / "dplan" / "2026-10-28_auto_sent").write_text("x")
    from datetime import datetime as _dt
    same_day = BOT._sent_after("2026-10-28", "auto_sent")
    ok(BOT._sent_after("2026-10-27", "auto_sent") and not BOT._sent_after("2026-10-29", "auto_sent")
       and same_day == (_dt.now().hour < 15), "#1 _sent_after：晚上看下個交易日、早上補跑含當天")
