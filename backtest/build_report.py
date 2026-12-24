"""研究成果 → 單檔 HTML 報告。
讀：results/longrun_*、comp_season.csv、final_month.csv、revexp_A_*.csv、revexp_B.csv、dryrun/*/report.md
用法：python -X utf8 build_report.py → results/longrun_report.html
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from seasonal import tstat

B = Path(__file__).resolve().parent
R = B / "results"

# 長跑
nav = pd.read_csv(R / "longrun_nav.csv", index_col=0, parse_dates=True)
meta = json.loads((R / "longrun_metrics.json").read_text(encoding="utf-8"))
LR = ["comp4", "rev_confirm", "cap_weight", "0050"]
ALLM = ["comp4", "rev_confirm", "beta_core", "cap_weight", "laggard", "0050"]

# 比賽季 13 年
cs = pd.read_csv(R / "comp_season.csv")
STRATS = ["comp4", "rev_confirm", "rev_mom", "beta_core", "laggard", "cap_weight"]
comp = dict(years=cs.year.tolist(), r0050=cs.r0050.round(5).tolist(), p94=cs.field_p94.round(5).tolist(),
            ret={s: cs[s].round(5).tolist() for s in STRATS}, pct={s: cs[s + "_pct"].round(3).tolist() for s in STRATS})

# 月度（財報季拆分）：四規則來自 revexp_B（9 組參數平均），rev_confirm 正式版來自 final_month
rb = pd.read_csv(R / "revexp_B.csv", parse_dates=["start"])
rb = rb[~rb.comp].assign(ex=lambda x: x.ret - x.r0050)
rb["season"] = np.where(rb.start.dt.month.isin([3, 4, 7, 10]), "earn", "other")
w = rb.groupby(["rule", "season", "start"]).ex.mean().reset_index()
season = {}
for (rule, s), g in w.groupby(["rule", "season"]):
    season.setdefault(rule, {})[s] = dict(mean=float(g.ex.mean()), t=float(tstat(g.ex)), n=int(len(g)))
fm = pd.read_csv(R / "final_month_comp4.csv", parse_dates=["start"])
fm["ex"] = fm.ret - fm.r0050
fm["season"] = np.where(fm.start.dt.month.isin([3, 4, 7, 10]), "earn", "other")
final_season = {s: dict(mean=float(g.ex.mean()), t=float(tstat(g.ex)), n=int(len(g)), win=float((g.ex > 0).mean()),
                        top6=float((g.pct >= .94).mean())) for s, g in fm.groupby("season")}
final_season["all"] = dict(mean=float(fm.ex.mean()), t=float(tstat(fm.ex)), n=int(len(fm)), win=float((fm.ex > 0).mean()),
                           top6=float((fm.pct >= .94).mean()))

# 3×3
grid = {}
for key in ["comp", "month"]:
    a = pd.read_csv(R / f"revexp_A_{key}.csv")
    grid[key] = {f"{r}|{p}": [float(a[f"{r}|{p}"].mean()), float(tstat(a[f"{r}|{p}"]))]
                 for r in ["R高", "R中", "R低"] for p in ["P低", "P中", "P高"]}

# D-Plan 空跑
dry = []
for f in sorted((B / "dryrun").glob("*/report.md")):
    line = f.read_text(encoding="utf-8").splitlines()[2]
    mm = re.search(r"報酬 ([+\-\d.]+)%、警告 (\d+)；D-Plan 驗證錯誤 (\d+) 筆；記帳 vs 引擎 NAV 最大差 ([\d,.]+) 元", line)
    if mm:
        dry.append(dict(season=f.parent.name, ret=float(mm.group(1)) / 100, warn=int(mm.group(2)),
                        errors=int(mm.group(3)), diff=mm.group(4), days=24))

# 三個想法：賭營收、除權息、離高點遠
rv = json.loads((R / "rev_event.json").read_text(encoding="utf-8")) if (R / "rev_event.json").exists() else {}
exh = pd.read_csv(R / "exdiv_history.csv", dtype={"sid": str})
KIND = {"tse_spo": "現金增資除權", "capital_reduction_tse": "減資", "tse_rights": "配股", "tse_cash": "現金除息", "otc_div": "除權息"}
exdiv_hist = [dict(year=int(r.year), sid=r.sid, name=r.name, date=str(r.ex_date)[:10], kind=KIND.get(r.kind, r.kind),
                   loss=float(r.mult - 1) if r.kind == "tse_spo" else None) for r in exh.itertuples()]
upf = B.parent / "data" / "exdiv_upcoming.csv"
exdiv_up = pd.read_csv(upf, dtype={"sid": str}).fillna("").to_dict("records") if upf.exists() else []
la = pd.read_csv(R / "lag_high_A.csv", parse_dates=["start"])


def _d(sub, col="dd252"):
    x = sub[f"{col}|R高|離高點遠"] - sub[f"{col}|R高|貼近高點"]
    return dict(mean=float(x.mean()), t=float(tstat(x)), n=int(x.notna().sum()), win=int((x > 0).sum()))


lag = dict(rows=[["全年每月", _d(la[~la.comp])], ["大盤已近一年高點的月份", _d(la[(~la.comp) & la.near])],
                 ["大盤離高點 >5% 的月份", _d(la[(~la.comp) & ~la.near])],
                 ["比賽季：大盤近高點的年份", _d(la[la.comp & la.near])], ["比賽季：大盤先跌的年份", _d(la[la.comp & ~la.near])]])
lb = pd.read_csv(R / "lag_high_B.csv", parse_dates=["start"])
lb["ex"] = lb.ret - lb.r0050
lb["season"] = np.where(lb.comp, "比賽季", np.where(lb.start.dt.month.isin([3, 4, 7, 10]), "財報季", "其他月"))
lag["strat"] = [dict(rule=r, season=sn, mean=float(g.ex.mean()), t=float(tstat(g.ex)), top6=float((g.pct >= .94).mean()), n=len(g))
                for (r, sn), g in lb.groupby(["rule", "season"])]
_lh = (R / "lag_high.md").read_text(encoding="utf-8")
lag["cand"] = [c for c in ([x.strip() for x in line.strip("|").split("|")] for line in _lh.split("## C.")[1].splitlines())
               if len(c) == 7 and c[0].isdigit()]
lag["asof"] = _lh.split("資料到 ")[1][:10]

plan = json.loads((R / "plan_preview.json").read_text(encoding="utf-8")) if (R / "plan_preview.json").exists() else {}
cf = json.loads((R / "tsmc_cf.json").read_text(encoding="utf-8")) if (R / "tsmc_cf.json").exists() else {}

q7 = json.loads((R / "quick_1007.json").read_text(encoding="utf-8"))
ll = pd.read_csv(R / "leadlag_daily.csv")
e3 = pd.read_csv(R / "exp_1007_E3.csv")
e4 = pd.read_csv(R / "exp_1007_E4.csv", parse_dates=["start"])
e4["earn"] = e4.start.dt.month.isin([3, 4, 7, 10])
sa = pd.read_csv(R / "exp_1007_S.csv", parse_dates=["start"])
sb = pd.read_csv(R / "exp_1007_S_rev_confirm_comp4.csv", parse_dates=["start"])
fmc = pd.read_csv(R / "final_month_comp4.csv", parse_dates=["start"])
cmp_rows = []
for nm, src, rule in [("rev_confirm（原正式）", sa, "rev_confirm"), ("rev_near_high（貼近高點）", sa, "rev_near_high"), ("comp4（四因子等權）", sb, "comp4")]:
    g = src[src.rule == rule].assign(ex=lambda x: x.ret - x.r0050)
    grp = np.where(g.comp, "comp", np.where(g.start.dt.month.isin([3, 4, 7, 10]), "earn", "other"))
    r3 = g[(~g.comp) & (g.start >= "2023-01-01")]
    cmp_rows.append(dict(name=nm, **{k: dict(mean=float(x.ex.mean()), t=float(tstat(x.ex)), top6=float((x.pct >= .94).mean()))
                                     for k, x in g.groupby(grp)}, r3=float(r3.ex.mean())))
# 走勢前推選型
cand = []
a_ = pd.read_csv(R / "final_month.csv", parse_dates=["start"]).assign(rule="rev_confirm")
cand.append(a_[["start", "rule", "ret", "r0050"]])
cand.append(sa[(~sa.comp) & (sa.rule == "rev_near_high")][["start", "rule", "ret", "r0050"]])
cand.append(sb[(~sb.comp) & (sb.rule == "comp4")][["start", "rule", "ret", "r0050"]])
vv = pd.read_csv(R / "revexp_B.csv", parse_dates=["start"])
vv = vv[~vv.comp].groupby(["start", "rule"])[["ret", "r0050"]].mean().reset_index()
cand.append(vv[vv.rule.isin(["rev3v12", "core5", "rev_gap"])])
PP = pd.concat(cand).assign(ex=lambda x: x.ret - x.r0050).pivot_table(index="start", columns="rule", values="ex").dropna()
wf = []
for y in range(2017, 2027):
    past, cur = PP[PP.index.year < y], PP[PP.index.year == y]
    if len(cur):
        b_ = past.mean().idxmax()
        wf.append(dict(year=y, pick=b_, ex=float(cur[b_].mean())))
wf_fixed = {k: float(np.mean([PP[PP.index.year == w["year"]][k].mean() for w in wf])) for k in PP.columns}
d1007 = dict(
    etf=q7["etf_perf"], as_=q7["as_preview"], as25=q7["as_2025"], periods=q7["periods"],
    ll=dict(fill=float(ll.ic_fill.mean()), t_fill=float(tstat(ll.ic_fill)), post0=float(ll.ic_post0.mean()), t_post0=float(tstat(ll.ic_post0)),
            post1=float(ll.ic_post1.mean()), t_post1=float(tstat(ll.ic_post1)), top3=float(ll.top3_post1.mean())),
    e3=dict(revq_all=float(e3.revq_pre.mean()), revq_t=float(tstat(e3.revq_pre)), revq_q3=float(e3[e3.season == 3].revq_pre.mean()),
            revq_q3t=float(tstat(e3[e3.season == 3].revq_pre)), post10_q3=float(e3[e3.season == 3].surp_post10.mean()),
            hot_q3=float(e3[e3.season == 3].hot_post10.mean())),
    e4={nm: dict(all=float(e4[f"{nm}_top"].mean()), earn=float(e4[e4.earn][f"{nm}_top"].mean()),
                 r3=float(e4[e4.start >= "2023-01-01"][f"{nm}_top"].mean())) for nm in ["rev", "eq4", "dyn_ic", "rev_near"]},
    cmp=cmp_rows, wf=wf, wf_fixed=wf_fixed,
    comp4_month=dict(all=float((fmc.ret - fmc.r0050).mean()), t=float(tstat(fmc.ret - fmc.r0050))))

payload = dict(d1007=d1007, plan=plan, cf=cf, ideas=dict(rev=rv, exdiv_hist=exdiv_hist, exdiv_up=exdiv_up, lag=lag),
    dates=[d.strftime("%Y-%m-%d") for d in nav.index],
    series={k: [round(v / 1e8, 3) for v in nav[k].tolist()] for k in LR},
    lr_order=LR, all_order=[k for k in ALLM if k in {m["name"] for m in meta["metrics"]}],
    metrics={m["name"]: m for m in meta["metrics"]}, yearly={str(y): v for y, v in meta["yearly"].items()},
    comp=comp, season=season, final_season=final_season, grid=grid, dry=dry,
    tsmc=[("2016", 24.1), ("2019", 27.8), ("2022", 38.8), ("2024", 49.0), ("2025", 52.8), ("2026", 50.3)],
    start=nav.index[0].strftime("%Y-%m-%d"), end=nav.index[-1].strftime("%Y-%m-%d"))

html = r"""<title>賽制長跑回測</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Noto+Sans+TC:wght@400;500;700&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* 版面：單欄研究報告，依決策順序：結論 → 比賽季 → 財報季 → 落差 vs 確認 → 長跑 → 為何輸 0050 → 管線 → 口徑。數字一律等寬。 */
:root{
  --bg:#f6f7f9; --panel:#ffffff; --ink:#15181d; --ink-2:#4a515c; --ink-3:#7a828e; --rule:#dfe3e8;
  --bench:#15181d; --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; --muted:#aab1bb;
  --pos:#1f7a4d; --neg:#c23b3b;
  --sans:"Noto Sans TC","PingFang TC","Microsoft JhengHei",system-ui,sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,"Cascadia Mono",Consolas,monospace;
}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){color-scheme:dark;
  --bg:#121417; --panel:#1a1d21; --ink:#eef0f3; --ink-2:#b6bcc6; --ink-3:#858c97; --rule:#2c3138;
  --bench:#eef0f3; --s1:#3987e5; --s2:#d95926; --s3:#199e70; --muted:#5b636e; --pos:#5cc58f; --neg:#ef7a7a;}}
:root[data-theme="dark"]{color-scheme:dark;
  --bg:#121417; --panel:#1a1d21; --ink:#eef0f3; --ink-2:#b6bcc6; --ink-3:#858c97; --rule:#2c3138;
  --bench:#eef0f3; --s1:#3987e5; --s2:#d95926; --s3:#199e70; --muted:#5b636e; --pos:#5cc58f; --neg:#ef7a7a;}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--ink);font:15px/1.65 var(--sans);padding-inline:16px;padding-block:28px 56px}
.wrap{max-width:980px;margin:0 auto;display:grid;gap:24px}
header{display:grid;gap:8px}
.eyebrow{font:500 12px/1 var(--mono);letter-spacing:.08em;color:var(--ink-3);text-transform:uppercase}
h1{font-size:30px;line-height:1.25;margin:0;text-wrap:balance;font-weight:700}
h2{font-size:18px;margin:0;font-weight:700;text-wrap:balance}
p{margin:0}
.lede{color:var(--ink-2);max-width:66ch}
section{background:var(--panel);border:1px solid var(--rule);border-radius:10px;padding:20px;display:grid;gap:14px}
.sub{color:var(--ink-3);font-size:13px}
.body{color:var(--ink-2);max-width:70ch}
.num{font-family:var(--mono);font-variant-numeric:tabular-nums}
.tbl{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{padding:7px 10px;text-align:right;border-bottom:1px solid var(--rule);white-space:nowrap}
th{font-weight:500;color:var(--ink-3);font-size:12px;letter-spacing:.04em}
td:first-child,th:first-child{text-align:left}
td.best{font-weight:700}
.key{display:inline-flex;align-items:center;gap:8px}
.sw{width:14px;height:3px;border-radius:2px;display:inline-block;flex:none}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;color:var(--ink-2)}
.chart{position:relative}
.chart svg{display:block;width:100%;height:auto;overflow:visible}
.chart text{fill:var(--ink-3);font:11px var(--mono)}
.grid line{stroke:var(--rule)}
.tip{position:absolute;pointer-events:none;background:var(--panel);border:1px solid var(--rule);border-radius:8px;
  padding:8px 10px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,.12);min-width:190px;display:none;z-index:2}
.tip .d{font:500 12px var(--mono);color:var(--ink-3);margin-bottom:4px}
.tip .r{display:flex;justify-content:space-between;gap:12px}
.tip .r span:last-child{font-family:var(--mono)}
.spec{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
.spec div{border-top:2px solid var(--s1);padding-top:8px;display:grid;gap:2px}
.spec b{font-size:13px;color:var(--ink-3);font-weight:500}
.spec span{font-size:15px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.kpi{display:grid;gap:2px}
.kpi .v{font:500 24px/1.2 var(--mono);font-variant-numeric:tabular-nums}
.kpi .l{font-size:12px;color:var(--ink-3)}
.hm td{text-align:center;font-family:var(--mono);font-size:13px;border:2px solid var(--panel);border-radius:6px;padding:10px 6px}
.hm th{text-align:center}
.hm td.rl{text-align:left;font-family:var(--sans);color:var(--ink-3);background:none}
.split{display:grid;grid-template-columns:1fr 1fr;gap:20px;align-items:start}
@media (max-width:760px){.split{grid-template-columns:1fr} h1{font-size:24px}}
.bars{display:grid;gap:6px}
.bar{display:grid;grid-template-columns:44px 1fr 48px;align-items:center;gap:8px;font-size:13px}
.bar .t{height:10px;background:var(--rule);border-radius:3px;position:relative;overflow:hidden}
.bar .f{position:absolute;inset:0 auto 0 0;background:var(--ink-2);border-radius:3px}
.bar .cap{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--neg)}
.pill{display:inline-block;font:500 12px var(--mono);padding:2px 8px;border-radius:99px;border:1px solid var(--rule)}
.pill.ok{color:var(--pos);border-color:var(--pos)}
.idea{display:grid;gap:10px;padding-top:14px;border-top:1px solid var(--rule)}
.idea:first-of-type{border-top:none;padding-top:0}
h3{font-size:16px;margin:0;font-weight:700;text-wrap:balance}
details summary{cursor:pointer}
ul.notes{margin:0;padding-left:20px;color:var(--ink-2);display:grid;gap:4px;font-size:14px}
.yr td{font-family:var(--mono);font-size:13px}
:focus-visible{outline:2px solid var(--s1);outline-offset:2px}
</style>

<div class="wrap">
<header>
  <div class="eyebrow" id="span"></div>
  <h1>玉山初賽策略研究：營收確認動能（comp4）</h1>
  <p class="lede">每一條曲線都照初賽規則跑：官方下單公式、當日均價成交、持股 20–30 檔、台積電 ≤ 25%、其他 ≤ 10%、現金低於 25%、違規作廢。正式策略選在比賽期間證據最強的訊號：營收成長、而且股價已經開始確認的股票。</p>
</header>

<section>
  <h2>正式策略：comp4（10/07 起取代 rev_confirm）</h2>
  <div class="spec">
    <div><b>選股</b><span>四項等權評分：營收動能（3 個月 ÷ 12 個月）、60 日股價動能、貼近一年高點、籌碼（外資持股、股東人數變化、券資比等）；取分數最高者</span></div>
    <div><b>排除</b><span>分數後 1/3；未來 5 日有現金增資除權者</span></div>
    <div><b>結構</b><span>台積電 20%＋核心 8 檔各約 9.5%＋小部位補到 22 檔</span></div>
    <div><b>調整</b><span>第 1、11、21 個比賽日（開賽、10 月營收後、Q3 財報後）</span></div>
  </div>
  <div class="kpis" id="kpis"></div>
  <p class="sub">財報季＝3、4、7、10 月底開始的 24 日視窗，涵蓋年報、Q1、Q2、Q3 財報的公布期限；比賽 10/26–11/27 是其中之一。</p>
</section>

<section>
  <h2>比賽實戰規劃（目前最佳方案）</h2>
  <p class="body" id="p_lede"></p>
  <div class="idea">
    <h3>ETF 投資策略說明文件（官方格式草稿，10/21–10/26 繳交）</h3>
    <div class="tbl"><table id="p_etf"></table></div>
    <p class="sub">正式版須由 AI Agent 產製；這份是給 Agent 的內容依據。</p>
  </div>
  <div class="idea">
    <h3>24 個交易日怎麼走</h3>
    <div class="tbl"><table id="p_time"></table></div>
  </div>
  <div class="idea">
    <h3>預演：用最新資料產生的開賽首日持股</h3>
    <p class="body" id="p_hold_t"></p>
    <div class="tbl"><table id="p_hold"></table></div>
    <details><summary class="sub">D-Plan 片段（market_view、一筆事實、推論、決策、委託）</summary><pre id="p_json" style="white-space:pre-wrap;font:12px/1.5 var(--mono);color:var(--ink-2);margin:0"></pre></details>
  </div>
  <div class="idea">
    <h3>預期報酬區間（歷史回測，不是保證）</h3>
    <div class="tbl"><table id="p_exp"></table></div>
    <p class="sub" id="p_exp_t"></p>
  </div>
  <div class="idea">
    <h3>沒有台積電上限就贏不了 0050 嗎？</h3>
    <p class="body" id="p_cf_t"></p>
    <div class="tbl"><table id="p_cf"></table></div>
    <div class="tbl"><table id="p_cf2"></table></div>
  </div>
</section>

<section>
  <h2>10/07 隊伍討論：更新與實驗</h2>
  <div class="idea">
    <h3>規格差異（要問主辦方）</h3>
    <div class="tbl"><table>
      <thead><tr><th>項目</th><th style="text-align:left">比賽辦法 PDF</th><th style="text-align:left">討論文件</th><th style="text-align:left">目前處理</th></tr></thead>
      <tbody>
        <tr><td>Active Share</td><td style="text-align:left">前 10 大、≥ 20%</td><td style="text-align:left">前 15 大、≥ 15%</td><td style="text-align:left;white-space:normal" id="d_as"></td></tr>
        <tr><td>除權息</td><td style="text-align:left">除息金額期末加回</td><td style="text-align:left">除權息金額／股數期末加回</td><td style="text-align:left;white-space:normal">配股是否也延後未確認；比賽季內 150 檔幾乎沒有配股事件，影響小</td></tr>
        <tr><td>決策時點</td><td style="text-align:left">前一日 19:30～當日 08:55</td><td style="text-align:left">T 日 08:00–08:30（可看美股收盤、日韓開盤）</td><td style="text-align:left;white-space:normal">已測：隔夜資訊會在當日均價反映掉（見下）</td></tr>
      </tbody></table></div>
  </div>
  <div class="idea">
    <h3>00981A 等主動 ETF：比賽不能買，但證明了不靠台積電權重也能大幅贏 0050</h3>
    <p class="body" id="d_etf_t"></p>
    <div class="tbl"><table id="d_etf"></table></div>
  </div>
  <div class="idea">
    <h3>美股 → 台股聯動：成交價是當日均價，訊息已經在價格裡</h3>
    <p class="body" id="d_ll"></p>
  </div>
  <div class="idea">
    <h3>財報事件：財報前持有有效，財報後追價無效</h3>
    <p class="body" id="d_e3"></p>
  </div>
  <div class="idea">
    <h3>IC 動態權重 vs 固定等權 → 改用四因子等權（comp4）</h3>
    <div class="tbl"><table id="d_e4"></table></div>
    <div class="tbl"><table id="d_cmp"></table></div>
    <p class="body" id="d_wf"></p>
  </div>
  <div class="idea">
    <h3>回測期間：全期 vs 近 5 年 vs 近 3 年（原正式 rev_confirm）</h3>
    <div class="tbl"><table id="d_per"></table></div>
  </div>
</section>

<section>
  <h2>三個想法的檢驗</h2>
  <div class="idea">
    <h3>1. 賭營收公告：資訊在 10 號前就反映完了</h3>
    <p class="body" id="i1t"></p>
    <div class="tbl"><table id="i1a"></table></div>
    <div class="tbl"><table id="i1b"></table></div>
    <p class="sub" id="i1c"></p>
  </div>
  <div class="idea">
    <h3>2. 除權息：現金股息不吃虧，現金增資除權才會</h3>
    <p class="body">比賽辦法註 1（10/05 更新）：除息金額與除權股數都由主辦方累積、初賽結束時加回最終淨值（股數以最後一日收盤價計），所以現金股息與配股都不會消失，只是這段期間不能再投入（8.3% 持股、季配 0.75% 的股息，就算大盤再漲 5% 也只少賺約 0.003% 淨值）。真正會吃虧的是<b>現金增資除權</b>：股價扣掉認購權價值，比賽卻不能認購。過去 13 個比賽季裡，150 檔的除權事件幾乎都是這一種。主辦方是否補償未確認，回測一律當作不補償；策略在除權前 5 個交易日不買、已持有就賣出。</p>
    <div class="tbl"><table id="i2a"></table></div>
    <p class="sub" id="i2b"></p>
  </div>
  <div class="idea">
    <h3>3. 離高點最遠、營收還在飆：只在大盤先跌過的年份有效</h3>
    <p class="body">營收前 1/3 的股票裡，比較「距一年高點最遠的 1/3」與「最貼近高點的 1/3」之後 24 日的超額報酬。比賽季平均是正的，但全部來自大盤先大跌、之後反彈的年份（2018、2022）。大盤已經回到高點附近時，離高點遠的股票反而繼續落後。最新資料日（10/06）0050 就在一年高點 5% 以內。</p>
    <div class="tbl"><table id="i3a"></table></div>
    <div class="tbl"><table id="i3b"></table></div>
    <details><summary class="sub">現況觀察名單：營收前 1/3 中距半年高點最遠的 15 檔（不是推薦）</summary><div class="tbl"><table id="i3c"></table></div></details>
  </div>
</section>

<section>
  <h2>比賽季 13 年（每年 10/26 起 24 個交易日）</h2>
  <div class="chart" id="cbar"></div>
  <div class="tbl"><table id="ct"></table></div>
  <p class="sub">括號是在 1,000 個隨機合規組合裡的百分位；94% 以上約等於進前 6%。13 個樣本，任何策略的比賽季超額 t 值都不到 2。</p>
</section>

<section>
  <h2>營收行情集中在財報季</h2>
  <p class="body">同一套營收規則，按視窗開始月份拆開。財報季視窗的超額明顯為正，其他月份接近零或為負。比賽期間剛好涵蓋 Q3 財報期限（11/14）。</p>
  <div class="legend"><span class="key"><span class="sw" style="background:var(--s1)"></span>財報季視窗</span><span class="key"><span class="sw" style="background:var(--muted)"></span>其他月份</span></div>
  <div class="chart" id="sbar"></div>
  <p class="sub">每 24 日平均超額 vs 0050，括號 t 值。四條規則各取 9 組參數（持股 5/8/12 × 台積電 15/20/21.4%）的平均，所以帶寬已經含在裡面。</p>
</section>

<section>
  <h2>「營收強但股價沒反應」不成立</h2>
  <p class="body">營收 × 60 日股價動能各切三等份。營收強的那一列裡，股價已經領先的比還沒反應的好；全年差距是 −1.29%（t −2.50）。另一個訊號更清楚：比賽季裡「營收弱、股價領先」的股票平均落後 2.73%，正式策略直接排除。</p>
  <div class="split">
    <div><p class="sub" style="margin-bottom:6px">比賽季（13 年）</p><div class="tbl"><table class="hm" id="hm1"></table></div></div>
    <div><p class="sub" style="margin-bottom:6px">全年每月（152 窗）</p><div class="tbl"><table class="hm" id="hm2"></table></div></div>
  </div>
  <p class="sub">格內是 24 日平均超額（對 150 檔等權），括號 t 值。綠＝正、紅＝負，顏色深淺依數值大小。</p>
</section>

<section>
  <h2>長跑：2015 起連續操作 vs 0050</h2>
  <div class="tbl"><table id="mt"></table></div>
  <div class="legend" id="lg1"></div>
  <div class="chart" id="c1"></div>
  <div class="chart" id="c2"></div>
  <p class="sub">淨值為對數刻度（億元）；下圖為回撤。長跑時股息除息日入現金、配股零股折現、股池每季重建、每 10 個交易日調整一次。</p>
</section>

<section>
  <h2>為什麼長跑很難勝過 0050</h2>
  <div class="split">
    <p class="body">台積電占上市市值前 50 大的比重從 2016 年的 24% 升到 2025 年的 53%，0050 跟著持有；比賽規定台積電最多 25%。反事實驗證（見「比賽實戰規劃」）：同一套選股把台積電權重放到跟 0050 一樣，長跑 116 億勝過 0050 的 100 億；限制在 20% 則打平。差距幾乎都在 2024 年這種台積電獨強的年份。24 天的比賽季裡，兩個版本對 0050 的平均超額幾乎相同。比賽裡其他隊伍受同一條限制，所以真正要贏的是他們。</p>
    <div class="bars" id="tsmc"></div>
  </div>
  <p class="sub">台積電市值 ÷ 上市市值前 50 大合計，近似 0050 的台積電權重。紅線＝比賽上限 25%。</p>
</section>

<section>
  <h2>每日 D-Plan 管線空跑</h2>
  <p class="body">用歷史比賽季逐日產出 D-Plan（指南 v4.2 結構），每份都跑本地驗證器（指南 8 項自我檢查＋格式規約），並用獨立記帳對照回測引擎的淨值。</p>
  <div class="tbl"><table id="dt"></table></div>
  <p class="sub">驗證器另有 9 個故意改壞的測試（手改股數、斷引用、前導零、姿態不符、現金區間不符、漏交代持股、檔名錯、賣超），全部抓到。官方 schema 與驗證程式尚未取得，以指南條文實作。</p>
</section>

<section>
  <h2>回測口徑</h2>
  <ul class="notes">
    <li>成交價＝當日成交金額 ÷ 成交股數；手續費 0.1425% 雙邊、證交稅 0.3%；無成交價不成交；股數變動日只能出清。</li>
    <li>股池用當時市值重建（開賽月往前 3 個月的月底），與官方 2026 名單重疊 147/150；市場別用現況，有輕微存活偏差。</li>
    <li>比賽季與月度視窗：除息金額期末才加回（照比賽註 1）；長跑改為除息日入現金。</li>
    <li>對手場是無技能的隨機合規組合（買進持有），只用來定位，不代表其他隊伍的實際水準。</li>
    <li>營收訊號以 FinLab 月營收的公布期限日為可用日；族群補漲的主題分類是 2023 年起的現況快照（輕微前視，只影響已否定的那組測試）。</li>
  </ul>
</section>
</div>

<script>
const D = __DATA__;
const COLOR = {comp4:"--s1", rev_confirm:"--s2", cap_weight:"--s3", "0050":"--bench", laggard:"--muted", rev_mom:"--muted", beta_core:"--muted"};
const LABEL = {comp4:"comp4（正式）", rev_confirm:"rev_confirm（原正式）", beta_core:"beta_core", cap_weight:"cap_weight", laggard:"laggard", rev_mom:"rev_mom", "0050":"0050 總報酬"};
const pct=(v,d=1)=>(v>=0?"+":"")+(v*100).toFixed(d)+"%";
const sw=n=>`<span class="sw" style="background:var(${COLOR[n]||"--muted"})"></span>`;
document.getElementById("span").textContent=`2013–2026 · 比賽季 13 年 · 月度 152 窗 · 長跑 ${D.start} – ${D.end}`;

// KPI
(function(){const fs=D.final_season, cr=D.comp.ret.comp4, r0=D.comp.r0050;
  const ex=cr.map((v,i)=>v-r0[i]); const win=ex.filter(v=>v>0).length;
  const top=D.comp.pct.comp4.filter(v=>v>=.94).length;
  const k=[[pct(fs.earn.mean,2),`財報季視窗平均超額 vs 0050（t ${fs.earn.t.toFixed(2)}，${fs.earn.n} 窗）`],
    [pct(fs.other.mean,2),`其他月份平均超額（t ${fs.other.t.toFixed(2)}，${fs.other.n} 窗）`],
    [`${win}/${cr.length}`,"比賽季贏 0050 的年數"],[`${top}/${cr.length}`,"比賽季進前 6% 的年數"]];
  document.getElementById("kpis").innerHTML=k.map(([v,l])=>`<div class="kpi"><span class="v">${v}</span><span class="l">${l}</span></div>`).join("");})();

// 10/07 討論
(function(){const X=D.d1007; if(!X) return; const tf=v=>(v>=0?"+":"")+v.toFixed(2);
  document.getElementById("d_as").textContent=`兩種都算。首日預演最低：前 10 大 ${(X.as_.as10*100).toFixed(1)}%、前 15 大 ${(X.as_.as15*100).toFixed(1)}%；2025 比賽季逐日最低 ${(X.as25.min10*100).toFixed(1)}% / ${(X.as25.min15*100).toFixed(1)}%，都遠高於門檻`;
  const f=X.etf.find(e=>e.etf==="00981A");
  document.getElementById("d_etf_t").textContent=`比賽只能買 150 檔個股，持有 ETF 會被記警告。00981A 上市 ${f.days} 個交易日總報酬 ${pct(f.ret)}，同期 0050 ${pct(f.r0050)}；它的台積電只有約 10%，前 15 大幾乎都是貼近高點的 AI 供應鏈龍頭。這直接反駁了「沒有台積電權重就贏不了」。下表是各主動 ETF 與我們原正式策略同期比較（rev_confirm 在這段期間落後 0050，促成了 comp4 的升級）。`;
  document.getElementById("d_etf").innerHTML="<thead><tr><th>ETF</th><th>名稱</th><th>起算</th><th>ETF 總報酬</th><th>0050</th><th>rev_confirm</th></tr></thead><tbody>"+
    X.etf.filter(e=>e.days>=150).map(e=>`<tr><td class="num">${e.etf}</td><td>${e.name}</td><td class="num">${e.start}</td><td class="num" style="color:var(${e.ret>=e.r0050?"--pos":"--neg"})">${pct(e.ret)}</td><td class="num">${pct(e.r0050)}</td><td class="num">${pct(e.rev_confirm)}</td></tr>`).join("")+"</tbody>";
  document.getElementById("d_ll").textContent=`38 檔有美股對應（例如 MU→南亞科、華邦電），2016 年起逐日檢驗。美股前一晚的漲跌和「當日均價相對前收」高度相關（IC ${X.ll.fill.toFixed(3)}，t ${tf(X.ll.t_fill)}），也就是訊息在成交前就反映了；成交後到當日收盤 IC ${X.ll.post0.toFixed(3)}、到隔日收盤 ${X.ll.post1.toFixed(3)}。每天買美股對應漲最多的 3 檔，平均只多 ${pct(X.ll.top3,3)}，低於一買一賣成本 0.59%。日韓開盤同樣只解釋跳空。唯一實用的是執行細節：美國半導體前一晚大漲 3% 以上時，半導體的買單延後一天。`;
  document.getElementById("d_e3").textContent=`以季財報法定期限（Q3 為 11/14，在比賽期間內）為錨。事前就知道的「季營收年增」前 1/5 減後 1/5，在期限前 10 個交易日多賺 ${pct(X.e3.revq_all,2)}（t ${tf(X.e3.revq_t)}）；只看 Q3 是 ${pct(X.e3.revq_q3,2)}（t ${tf(X.e3.revq_q3t)}）。期限後追價在 Q3 不顯著（${pct(X.e3.post10_q3,2)}），財報前已大漲又驚喜好的股票之後反而 ${pct(X.e3.hot_q3,2)}。作法：開賽時就用 Q3 營收持有，11/14 之後的調整不追高。`;
  const L4={rev:"只用營收",eq4:"四因子等權",dyn_ic:"四因子 IC 動態權重",rev_near:"營收＋貼近高點"};
  document.getElementById("d_e4").innerHTML="<thead><tr><th>合成分數（訊號層，前 1/5 平均超額）</th><th>全部月度窗</th><th>財報季窗</th><th>近 3 年</th></tr></thead><tbody>"+
    Object.entries(L4).map(([k,n])=>`<tr><td>${n}</td><td class="num">${pct(X.e4[k].all,2)}</td><td class="num">${pct(X.e4[k].earn,2)}</td><td class="num">${pct(X.e4[k].r3,2)}</td></tr>`).join("")+"</tbody>";
  document.getElementById("d_cmp").innerHTML="<thead><tr><th>策略（比賽引擎全規則）</th><th>比賽季超額</th><th>財報季超額</th><th>其他月超額</th><th>近 3 年</th><th>比賽季進前 6%</th></tr></thead><tbody>"+
    X.cmp.map(c=>`<tr><td>${c.name}</td><td class="num">${pct(c.comp.mean,2)}</td><td class="num">${pct(c.earn.mean,2)}（t ${tf(c.earn.t)}）</td><td class="num">${pct(c.other.mean,2)}</td><td class="num">${pct(c.r3,2)}</td><td class="num">${Math.round(c.comp.top6*100)}%</td></tr>`).join("")+"</tbody>";
  const picks=[...new Set(X.wf.map(w=>w.pick))].join("、");
  document.getElementById("d_wf").textContent=`IC 動態權重每月權重變動約 39%，結果比固定等權差，和 V5、V8 的結論一致，所以用固定等權。為了排除「看過結果才挑」的偏差，做了走勢前推選型：每年只用之前的月度視窗在 6 個候選裡挑最好的，2017–2026 每年挑到的都是 ${picks}，樣本外平均每窗超額 ${pct(X.wf.reduce((a,w)=>a+w.ex,0)/X.wf.length,2)}（固定 rev_confirm 同期 ${pct(X.wf_fixed.rev_confirm,2)}）。另有對抗審查：未發現前視；拿掉籌碼因子仍有 220 億、Sharpe 1.34，報酬主要來自營收＋動能＋貼近高點的合成。`;
  document.getElementById("d_per").innerHTML="<thead><tr><th>期間</th><th>比賽季超額</th><th>財報季窗超額</th><th>全部月窗超額</th><th>長跑年化 rev_confirm</th><th>0050</th></tr></thead><tbody>"+
    X.periods.map(p=>`<tr><td>${p.period}</td><td class="num">${pct(p.comp_ex,2)}（${p.comp_win}/${p.comp_n}）</td><td class="num">${pct(p.earn_ex,2)}（t ${tf(p.earn_t)}）</td><td class="num">${pct(p.all_ex,2)}（t ${tf(p.all_t)}）</td><td class="num">${pct(p.cagr_rc)}</td><td class="num">${pct(p.cagr_0050)}</td></tr>`).join("")+"</tbody>";
})();

// 比賽實戰規劃
(function(){const P=D.plan, CF=D.cf; if(!P.etf) return;
  const tf=v=>(v>=0?"+":"")+v.toFixed(2);
  document.getElementById("p_lede").textContent="以下用正式策略 comp4 套進比賽的每一個繳交物與時程。持股預演用的是 "+P.asof+" 的收盤資料、"+P.rev_asof+" 公布的月營收（9 月營收 10/12 才公布）；開賽前一晚會用當時資料重算，名單會變。";
  const ck=Object.fromEntries(P.etf_check.map(x=>[x.field,x]));
  const row=(f,v)=>{const c=ck[f]; return `<tr><td>${f}</td><td style="white-space:normal;text-align:left">${v}</td><td class="num">${c?c.count+" 字":""}</td><td>${c?`<span class="pill${c.ok?" ok":""}">${c.ok?"符合":"不符"}：${c.rule}</span>`:""}</td></tr>`;};
  document.getElementById("p_etf").innerHTML="<thead><tr><th>欄位</th><th style='text-align:left'>內容</th><th>字數</th><th>格式</th></tr></thead><tbody>"+
    row("ETF 名稱",P.etf.name)+row("ETF 投資主題",P.etf.theme)+row("ETF 投資理念",P.etf.philosophy)+
    `<tr><td>選股因子</td><td style="white-space:normal;text-align:left">${P.etf.factors.map(([a,b])=>a+"："+b).join("<br>")}</td><td></td><td></td></tr></tbody>`;
  const T=[["10/21–10/26","繳交 ETF 投資策略說明文件（Agent 產製；提交後不能修改）"],["10/26（一，光復節補假）19:30 起","第 1 份 D-Plan（截止 10/27 08:55）：建倉 22 檔（台積電約 19–20%、核心 8 檔），首日依壓力測試保留約 10% 現金"],
    ["10/27（二）","首個交易日，以當日均價成交"],["第 2 個交易日起","每日 D-Plan：只做維護（現金 >6% 補進、權重逼近上限才減碼、現增除權前 5 日出清）"],
    ["約 11/9–11/10","10 月營收陸續公布 → 第 11 個交易日依新營收調整"],["11/14","Q3 財報公布期限"],
    ["第 21 個交易日（約 11/24）","依 Q3 財報後的營收與股價再調整一次"],["11/27","最後交易日：收盤 NAV＋累積股息＋延後返還的配股（以當日收盤價）＝成績"]];
  document.getElementById("p_time").innerHTML="<thead><tr><th>時間</th><th style='text-align:left'>動作</th></tr></thead><tbody>"+T.map(([a,b])=>`<tr><td class="num">${a}</td><td style="white-space:normal;text-align:left">${b}</td></tr>`).join("")+"</tbody>";
  document.getElementById("p_hold_t").textContent=`22 檔、估計首日現金 ${(P.est_cash*100).toFixed(1)}%；D-Plan 含 ${P.dplan_counts.observations} 筆事實、${P.dplan_counts.inferences} 筆推論、${P.dplan_counts.decisions} 筆決策、${P.dplan_counts.orders} 筆委託；姿態 ${P.posture.net_exposure_intent}，宣告現金區間 ${(P.posture.target_cash_pct_range[0]*100).toFixed(1)}–${(P.posture.target_cash_pct_range[1]*100).toFixed(1)}%。本地驗證：${P.verify_errors.length?P.verify_errors.length+" 筆錯誤":"0 錯誤"}。`;
  const RL={tsmc:"台積電核心",core:"核心",fill:"補位",stub:"湊檔數"};
  document.getElementById("p_hold").innerHTML="<thead><tr><th>代號</th><th>名稱</th><th>角色</th><th>張數</th><th>權重</th><th>合成分數百分位</th><th>營收 3v12</th><th>60 日報酬</th><th>貼近高點百分位</th><th>籌碼分數</th></tr></thead><tbody>"+
    P.holdings.map(h=>`<tr><td class="num">${h.sid}</td><td>${h.name}</td><td>${RL[h.role]||h.role}</td><td class="num">${h.lots}</td><td class="num">${(h.w*100).toFixed(2)}%</td><td class="num">${Math.round(h.rev_pct*100)}</td><td class="num">${h.rev3v12.toFixed(2)}</td><td class="num">${pct(h.mom60)}</td><td class="num">${Math.round(h.mom_pct*100)}</td><td class="num">${h.core5==null?"—":Math.round(h.core5*100)}</td></tr>`).join("")+"</tbody>";
  document.getElementById("p_json").textContent=JSON.stringify(P.sample,null,1);
  const E=P.expect, r=(o)=>`${pct(o.p10)} / ${pct(o.p50)} / ${pct(o.p90)}`;
  document.getElementById("p_exp").innerHTML="<thead><tr><th>情境</th><th>樣本</th><th>報酬 p10 / 中位 / p90</th><th>超額 vs 0050 p10 / 中位 / p90</th><th>最差</th><th>最好</th></tr></thead><tbody>"+
    `<tr><td>比賽季（10/26 起 24 日）</td><td class="num">${E.n_comp} 年</td><td class="num">${r(E.comp_ret)}</td><td class="num">${r(E.comp_ex)}</td><td class="num">${pct(E.comp_ret.min)}</td><td class="num">${pct(E.comp_ret.max)}</td></tr>`+
    `<tr><td>所有財報季視窗</td><td class="num">${E.n_earn} 窗</td><td class="num">${r(E.earn_ret)}</td><td class="num">${r(E.earn_ex)}</td><td class="num">${pct(E.earn_ret.min)}</td><td class="num">${pct(E.earn_ret.max)}</td></tr></tbody>`;
  document.getElementById("p_exp_t").textContent=`比賽季贏 0050 ${E.comp_win}/${E.n_comp} 年、進前 6% ${E.comp_top6}/${E.n_comp} 年；財報季視窗進前 6% 的比例 ${Math.round(E.earn_top6*100)}%（對手場為隨機合規組合）。報酬主要由大盤方向決定，策略的貢獻是平均每 24 日多出約 1–2%。`;
  if(CF.comp){
    const ec=CF.ex_cap, em=CF.ex_mkt, M=CF.metrics;
    document.getElementById("p_cf_t").textContent="有機會，而且在 24 天的比賽裡台積電上限幾乎不是問題。把同一套選股的台積電權重改成跟 0050 差不多（台積電占上市前 50 大市值比重，近年約 50%），比賽季 13 年平均贏 0050 "+pct(em.mean,2)+"（贏 "+em.win+"/13），和比賽規則下台積電 20% 的 "+pct(ec.mean,2)+"（贏 "+ec.win+"/13）幾乎一樣。上限真正吃掉的是長跑裡台積電獨強的年份（2024 年 20% 版 +23%、市值權重版 +41%）：長跑市值權重版 "+(M.rev_confirm_mkt.final_nav/1e8).toFixed(0)+" 億、0050 "+(M["0050"].final_nav/1e8).toFixed(0)+" 億、20% 版 "+(M.rev_confirm.final_nav/1e8).toFixed(0)+" 億。也就是說，選股本身有正貢獻，比賽期間要贏 0050 靠的是選股，不是台積電權重。";
    document.getElementById("p_cf").innerHTML="<thead><tr><th>年</th><th>台積電市值占比</th><th>0050</th><th>台積電 20%（比賽規則）</th><th>台積電≈0050（反事實）</th></tr></thead><tbody>"+
      CF.comp.map(x=>`<tr><td class="num">${x.year}</td><td class="num">${Math.round(x.tsmc_w*100)}%</td><td class="num">${pct(x.r0050)}</td><td class="num" style="color:var(${x.capped>=x.r0050?"--pos":"--neg"})">${pct(x.capped)}</td><td class="num" style="color:var(${x.mkt>=x.r0050?"--pos":"--neg"})">${pct(x.mkt)}</td></tr>`).join("")+"</tbody>";
    document.getElementById("p_cf2").innerHTML="<thead><tr><th>長跑 2015 起</th><th>期末淨值（億）</th><th>年化</th><th>Sharpe</th><th>最大回撤</th></tr></thead><tbody>"+
      [["0050","0050 總報酬"],["rev_confirm","台積電 20%（比賽規則）"],["rev_confirm_mkt","台積電≈0050（反事實）"]].map(([k,n])=>`<tr><td>${n}</td><td class="num">${(M[k].final_nav/1e8).toFixed(1)}</td><td class="num">${pct(M[k].cagr)}</td><td class="num">${M[k].sharpe.toFixed(2)}</td><td class="num">${(M[k].mdd*100).toFixed(1)}%</td></tr>`).join("")+"</tbody>";
  }
})();

// 三個想法
(function(){const I=D.ideas, rv=I.rev, tf=v=>(v>=0?"+":"")+v.toFixed(2);
  if(rv.surp){
    document.getElementById("i1t").textContent="以每月 10 號（法定期限）為錨，共 "+rv.n_months+" 個月。依「這次公布的營收 YoY」把股票排名，前 1/5 減後 1/5 的超額報酬，大部分在期限日之前就已出現（多數公司 10 號前就公布），之後只剩一點點。事前就能看到的上月 YoY 很會預測本月營收，卻幾乎預測不到公告前的股價。";
    const w=[["pre","期限日前 5 日（VWAP 進→前一日收）"],["post5","期限日後 5 日"],["post10","期限日後 10 日"]];
    document.getElementById("i1a").innerHTML="<thead><tr><th>窗口</th><th>營收驚喜 前1/5 − 後1/5</th><th>t</th><th>比賽季（11 月）</th></tr></thead><tbody>"+
      w.map(([k,n])=>`<tr><td>${n}</td><td class="num">${pct(rv.surp[k].all,2)}</td><td class="num">${tf(rv.surp[k].t)}</td><td class="num">${pct(rv.surp[k].nov,2)}</td></tr>`).join("")+"</tbody>";
    const pr=[["yoy_prev","上一次公布的 YoY"],["r3v12","營收 3 個月 ÷ 12 個月"]];
    document.getElementById("i1b").innerHTML="<thead><tr><th>事前就知道的訊號</th><th>預測本月驚喜 IC</th><th>預測公告前報酬 IC</th><th>公告前 5 日 前1/5−後1/5</th><th>t</th></tr></thead><tbody>"+
      pr.map(([k,n])=>`<tr><td>${n}</td><td class="num">${rv.pred[k].ic_surp.toFixed(3)}</td><td class="num">${rv.pred[k].ic_pre.toFixed(3)}</td><td class="num">${pct(rv.pred[k].ls_pre,2)}</td><td class="num">${tf(rv.pred[k].t_ls)}</td></tr>`).join("")+"</tbody>";
    const ind=rv.industry, hi=ind[0], lo=ind[ind.length-1];
    let c="產業別：公告前 5 日平均超額最高是"+hi.ind+" "+pct(hi.pre,2)+"（t "+tf(hi.t_pre)+"），最低是"+lo.ind+" "+pct(lo.pre,2)+"（t "+tf(lo.t_pre)+"），都低於一買一賣成本約 0.59%，不值得做事件交易。";
    if(rv.mops){c+=" MOPS 重大訊息有發布月營收的 "+rv.mops.stocks+" 檔（"+rv.mops.events+" 次）：公告日中位數每月 "+rv.mops.day_med.toFixed(0)+" 號，"+Math.round(rv.mops.after_close*100)+"% 在收盤後發布；公告前 5 日平均超額 "+pct(rv.mops.win.pre.mean,2)+"（t "+tf(rv.mops.win.pre.t)+"）、可下單後 5 日 "+pct(rv.mops.win.post5.mean,2)+"（t "+tf(rv.mops.win.post5.t)+"）。";}
    document.getElementById("i1c").textContent=c;}
  document.getElementById("i2a").innerHTML="<thead><tr><th>年</th><th>代號</th><th>名稱</th><th>除權日</th><th>類型</th><th>不補償時的損失</th></tr></thead><tbody>"+
    I.exdiv_hist.map(r=>`<tr><td class="num">${r.year}</td><td class="num">${r.sid}</td><td>${r.name}</td><td class="num">${r.date}</td><td>${r.kind}</td><td class="num">${r.loss==null?"—":"−"+(r.loss*100).toFixed(2)+"%"}</td></tr>`).join("")+"</tbody>";
  document.getElementById("i2b").textContent="目前已公告（證交所＋櫃買預告表，150 檔）："+(I.exdiv_up.length?I.exdiv_up.map(r=>r.sid+r.name+" "+String(r.ex_date).slice(0,10)+" "+r.kind).join("、"):"無")+"。每日管線盤後重抓。";
  const L=I.lag;
  document.getElementById("i3a").innerHTML="<thead><tr><th>情境（距一年高點）</th><th>離高點遠 − 貼近高點</th><th>t</th><th>正的次數</th></tr></thead><tbody>"+
    L.rows.map(([n,v])=>`<tr><td>${n}</td><td class="num" style="color:var(${v.mean>=0?"--pos":"--neg"})">${pct(v.mean,2)}</td><td class="num">${tf(v.t)}</td><td class="num">${v.win}/${v.n}</td></tr>`).join("")+"</tbody>";
  const S2=["比賽季","財報季","其他月"];
  document.getElementById("i3b").innerHTML="<thead><tr><th>策略（比賽規則）</th>"+S2.map(s=>`<th>${s}超額 vs 0050</th>`).join("")+"<th>比賽季進前 6%</th></tr></thead><tbody>"+
    ["rev_confirm","rev_far_high"].map(r=>{const g=s=>L.strat.find(x=>x.rule===r&&x.season===s);
      return `<tr><td>${r==="rev_far_high"?"rev_far_high（離高點遠＋營收強）":"rev_confirm（正式）"}</td>`+S2.map(s=>`<td class="num">${pct(g(s).mean,2)}（t ${tf(g(s).t)}）</td>`).join("")+`<td class="num">${Math.round(g("比賽季").top6*100)}%</td></tr>`;}).join("")+"</tbody>";
  document.getElementById("i3c").innerHTML="<thead><tr><th>代號</th><th>名稱</th><th>營收 3v12</th><th>營收百分位</th><th>距半年高</th><th>距一年高</th><th>60 日報酬</th></tr></thead><tbody>"+
    L.cand.map(c=>"<tr>"+c.map((x,i)=>`<td class="${i>1?"num":""}">${x}</td>`).join("")+"</tr>").join("")+"</tbody>";
})();

// 比賽季：rev_confirm 對 0050 超額長條＋表
(function(){const yrs=D.comp.years, ex=D.comp.ret.comp4.map((v,i)=>v-D.comp.r0050[i]);
  const W=960,H=200,ml=48,mr=10,mt=10,mb=24,iw=W-ml-mr,ih=H-mt-mb; const lim=Math.max(.06,...ex.map(Math.abs))*1.1;
  const y=v=>mt+(1-(v+lim)/(2*lim))*ih, bw=iw/yrs.length;
  let s=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="comp4 每年比賽季超額 vs 0050"><g class="grid">`;
  [-.06,-.03,0,.03,.06].forEach(v=>{if(Math.abs(v)>lim)return; s+=`<line x1="${ml}" x2="${W-mr}" y1="${y(v)}" y2="${y(v)}"${v===0?' style="stroke:var(--ink-3)"':""}/><text x="${ml-8}" y="${y(v)+4}" text-anchor="end">${pct(v,0)}</text>`;});
  s+="</g>";
  yrs.forEach((yr,i)=>{const x=ml+i*bw+bw*.2, v=ex[i], y0=y(0), y1=y(v), h=Math.max(2,Math.abs(y1-y0));
    s+=`<rect x="${x}" y="${Math.min(y0,y1)}" width="${bw*.6}" height="${h}" rx="3" fill="var(${v>=0?"--pos":"--neg"})"><title>${yr}：comp4 ${pct(D.comp.ret.comp4[i])}，0050 ${pct(D.comp.r0050[i])}，超額 ${pct(v)}</title></rect>`;
    s+=`<text x="${x+bw*.3}" y="${H-6}" text-anchor="middle">${String(yr).slice(2)}</text>`;});
  document.getElementById("cbar").innerHTML=s+"</svg>";
  const S=["comp4","rev_confirm","rev_mom","beta_core","cap_weight","laggard"];
  let h="<thead><tr><th>年</th><th>0050</th>"+S.map(n=>`<th>${n}</th>`).join("")+"</tr></thead><tbody>";
  yrs.forEach((yr,i)=>{const best=Math.max(...S.map(n=>D.comp.ret[n][i]));
    h+=`<tr class="yr"><td>${yr}</td><td class="num">${pct(D.comp.r0050[i])}</td>`+S.map(n=>{const v=D.comp.ret[n][i];
      return `<td class="num${v===best?" best":""}" style="color:var(${v>=D.comp.r0050[i]?"--pos":"--neg"})">${pct(v)}<span style="color:var(--ink-3)">（${Math.round(D.comp.pct[n][i]*100)}%）</span></td>`}).join("")+"</tr>";});
  const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
  h+=`<tr><td><b>平均</b></td><td class="num">${pct(mean(D.comp.r0050))}</td>`+S.map(n=>`<td class="num"><b>${pct(mean(D.comp.ret[n]))}</b></td>`).join("")+"</tr>";
  document.getElementById("ct").innerHTML=h+"</tbody>";})();

// 財報季分組長條
(function(){const rules=[["rev_confirm","rev_confirm"],["rev3v12","rev3v12（純營收）"],["core5","core5（V6 核心 5）"],["rev_gap","rev_gap（營收強股價沒反應）"]];
  const W=960,rowH=46,ml=230,mr=90,H=rules.length*rowH+30; const vals=rules.flatMap(([r])=>["earn","other"].map(s=>D.season[r][s].mean));
  const lim=Math.max(...vals.map(Math.abs))*1.15, x=v=>ml+(v+lim)/(2*lim)*(W-ml-mr);
  let s=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="財報季與其他月份平均超額"><g class="grid">`;
  [-.02,-.01,0,.01,.02].forEach(v=>{if(Math.abs(v)>lim)return; s+=`<line x1="${x(v)}" x2="${x(v)}" y1="0" y2="${H-24}"${v===0?' style="stroke:var(--ink-3)"':""}/><text x="${x(v)}" y="${H-8}" text-anchor="middle">${pct(v,0)}</text>`;});
  s+="</g>";
  rules.forEach(([r,lab],i)=>{const y0=i*rowH+6; s+=`<text x="0" y="${y0+20}" style="fill:var(--ink-2);font:13px var(--sans)">${lab}</text>`;
    [["earn","--s1",0],["other","--muted",18]].forEach(([k,c,dy])=>{const v=D.season[r][k], a=x(Math.min(0,v.mean)), b=x(Math.max(0,v.mean));
      s+=`<rect x="${a}" y="${y0+dy}" width="${Math.max(2,b-a)}" height="14" rx="3" fill="var(${c})"><title>${lab}｜${k==="earn"?"財報季":"其他月"}：${pct(v.mean,2)}（t ${v.t.toFixed(2)}，${v.n} 窗）</title></rect>`;
      s+=`<text x="${v.mean>=0?b+6:a-6}" y="${y0+dy+11}" text-anchor="${v.mean>=0?"start":"end"}" style="fill:var(--ink-2)">${pct(v.mean,2)}（${v.t.toFixed(1)}）</text>`;});});
  document.getElementById("sbar").innerHTML=s+"</svg>";})();

// 3×3 熱圖
function heat(id,g){const rows=["R高","R中","R低"], cols=["P低","P中","P高"]; const lim=Math.max(...Object.values(g).map(v=>Math.abs(v[0])));
  let h=`<thead><tr><th></th><th>股價落後</th><th>中</th><th>股價領先</th></tr></thead><tbody>`;
  rows.forEach(r=>{h+=`<tr><td class="rl">${{R高:"營收強",R中:"營收中",R低:"營收弱"}[r]}</td>`+cols.map(c=>{const [v,t]=g[`${r}|${c}`]; const a=Math.round(Math.min(1,Math.abs(v)/lim)*55);
    return `<td style="background:color-mix(in srgb, var(${v>=0?"--pos":"--neg"}) ${a}%, transparent)">${pct(v,2)}<br><span style="color:var(--ink-2);font-size:11px">t ${t.toFixed(1)}</span></td>`}).join("")+"</tr>";});
  document.getElementById(id).innerHTML=h+"</tbody>";}
heat("hm1",D.grid.comp); heat("hm2",D.grid.month);

// 長跑指標表
(function(){const cols=[["final_nav","期末淨值（億）",v=>(v/1e8).toFixed(1),"max"],["cagr","年化報酬",v=>pct(v),"max"],
    ["sharpe","Sharpe",v=>v.toFixed(2),"max"],["mdd","最大回撤",v=>(v*100).toFixed(1)+"%","max"],
    ["turnover_yr","年換手",v=>v==null?"—":v.toFixed(1)+"×",null],["cost_total","年成本拖累",v=>v==null?"—":(v*100).toFixed(1)+"%",null]];
  const O=D.all_order, best={}; cols.forEach(([k,,,dir])=>{if(!dir)return; const vs=O.map(n=>D.metrics[n][k]); best[k]=dir==="max"?Math.max(...vs):Math.min(...vs);});
  let h="<thead><tr><th>策略</th>"+cols.map(c=>`<th>${c[1]}</th>`).join("")+"</tr></thead><tbody>";
  O.forEach(n=>{const m=D.metrics[n]; h+=`<tr><td><span class="key">${sw(n)}${LABEL[n]}</span></td>`+cols.map(([k,,f])=>`<td class="num${best[k]===m[k]?" best":""}">${f(m[k]??null)}</td>`).join("")+"</tr>";});
  document.getElementById("mt").innerHTML=h+"</tbody>";
  document.getElementById("lg1").innerHTML=D.lr_order.map(n=>`<span class="key">${sw(n)}${LABEL[n]}</span>`).join("");})();

function lineChart(el,data,opt){const W=960,H=opt.h,ml=52,mr=opt.mr||110,mt=12,mb=26,iw=W-ml-mr,ih=H-mt-mb;
  const N=D.dates.length,t=D.dates.map(d=>Date.parse(d)),t0=t[0],t1=t[N-1],x=i=>ml+(t[i]-t0)/(t1-t0)*iw;
  const all=Object.values(data).flat(); const lo=opt.lo??Math.min(...all), hi=opt.hi??Math.max(...all);
  const f=opt.log?Math.log:(v=>v), flo=f(lo), fhi=f(hi), y=v=>mt+(1-(f(v)-flo)/(fhi-flo))*ih;
  let s=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${opt.aria}"><g class="grid">`;
  opt.ticks.forEach(v=>{if(v<lo||v>hi)return; s+=`<line x1="${ml}" x2="${W-mr}" y1="${y(v)}" y2="${y(v)}"/><text x="${ml-8}" y="${y(v)+4}" text-anchor="end">${opt.fmt(v)}</text>`;});
  s+="</g>"; [...new Set(D.dates.map(d=>d.slice(0,4)))].forEach(yy=>{const i=D.dates.findIndex(d=>d.startsWith(yy)); if(i>0) s+=`<text x="${x(i)}" y="${H-6}" text-anchor="middle">${yy}</text>`;});
  const step=Math.max(1,Math.floor(N/700));
  [...D.lr_order].reverse().forEach(n=>{const v=data[n]; let p=""; for(let i=0;i<N;i+=step) p+=(i?"L":"M")+x(i).toFixed(1)+","+y(v[i]).toFixed(1);
    p+="L"+x(N-1).toFixed(1)+","+y(v[N-1]).toFixed(1);
    s+=`<path d="${p}" fill="none" stroke="var(${COLOR[n]})" stroke-width="${n==="comp4"?2.25:1.75}" stroke-linejoin="round"${n==="0050"?' stroke-dasharray="5 3"':""}/>`;});
  if(opt.endLabels){const ends=D.lr_order.map(n=>({n,y:y(data[n][N-1]),v:data[n][N-1]})).sort((a,b)=>a.y-b.y);
    for(let i=1;i<ends.length;i++) if(ends[i].y-ends[i-1].y<14) ends[i].y=ends[i-1].y+14;
    ends.forEach(e=>{s+=`<circle cx="${x(N-1)}" cy="${y(e.v)}" r="3.5" fill="var(${COLOR[e.n]})" stroke="var(--panel)" stroke-width="2"/><text x="${W-mr+8}" y="${e.y+4}" style="fill:var(--ink-2)">${e.n} ${opt.fmt(e.v)}</text>`;});}
  s+=`<line class="cx" x1="0" x2="0" y1="${mt}" y2="${mt+ih}" stroke="var(--ink-3)" visibility="hidden"/><rect x="${ml}" y="${mt}" width="${iw}" height="${ih}" fill="transparent"/></svg><div class="tip"></div>`;
  el.innerHTML=s; const svg=el.querySelector("svg"),tip=el.querySelector(".tip"),cx=svg.querySelector(".cx");
  svg.addEventListener("pointermove",ev=>{const r=svg.getBoundingClientRect(),px=(ev.clientX-r.left)/r.width*W,tt=t0+(px-ml)/iw*(t1-t0);
    let a=0,b=N-1; while(b-a>1){const m=(a+b)>>1; if(t[m]<tt)a=m; else b=m;} const i=Math.abs(t[a]-tt)<Math.abs(t[b]-tt)?a:b, X=x(i);
    cx.setAttribute("x1",X);cx.setAttribute("x2",X);cx.setAttribute("visibility","visible");
    tip.innerHTML=`<div class="d">${D.dates[i]}</div>`+D.lr_order.map(n=>`<div class="r"><span class="key">${sw(n)}${n}</span><span>${opt.fmt(data[n][i])}</span></div>`).join("");
    tip.style.display="block"; tip.style.left=Math.min(r.width-tip.offsetWidth-4,X/W*r.width+12)+"px"; tip.style.top="8px";});
  svg.addEventListener("pointerleave",()=>{tip.style.display="none";cx.setAttribute("visibility","hidden");});}
lineChart(document.getElementById("c1"),D.series,{h:340,log:true,aria:"淨值對數刻度",ticks:[7.5,10,15,20,30,50,75,100],fmt:v=>v.toFixed(v<10?1:0)+" 億",endLabels:true});
const dd={}; D.lr_order.forEach(n=>{let pk=-1e9; dd[n]=D.series[n].map(v=>{pk=Math.max(pk,v); return v/pk-1;});});
lineChart(document.getElementById("c2"),dd,{h:200,aria:"回撤",ticks:[0,-.1,-.2,-.3,-.4,-.5],hi:0,lo:-.55,fmt:v=>(v*100).toFixed(0)+"%",mr:16});

document.getElementById("tsmc").innerHTML=D.tsmc.map(([y,v])=>`<div class="bar"><span class="num" style="color:var(--ink-3)">${y}</span><span class="t"><span class="f" style="width:${v/60*100}%"></span><span class="cap" style="left:${25/60*100}%"></span></span><span class="num">${v.toFixed(1)}%</span></div>`).join("");

document.getElementById("dt").innerHTML="<thead><tr><th>比賽季</th><th>交易日</th><th>驗證錯誤</th><th>記帳 vs 引擎淨值差</th><th>警告</th><th>報酬</th></tr></thead><tbody>"+
  D.dry.map(r=>`<tr><td>${r.season}</td><td class="num">${r.days}</td><td><span class="pill${r.errors===0?" ok":""}">${r.errors} 筆</span></td><td class="num">${r.diff} 元</td><td class="num">${r.warn}</td><td class="num">${pct(r.ret,2)}</td></tr>`).join("")+"</tbody>";
</script>
"""
out = R / "longrun_report.html"
out.write_text(html.replace("__DATA__", json.dumps(payload, ensure_ascii=False)), encoding="utf-8")
print(out, f"{out.stat().st_size / 1024:.0f} KB")
