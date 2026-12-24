> 本檔為初賽期間（2026-10-28）提交審查用的原始 README，保留原貌；文中的 `ops/archive`、`ops/datapack`、`ops/dplan` 等含比賽資料的目錄未收錄於此 repo。

# 主動台灣營收確認動能：AI Agent 基金經理人

玉山 AI CUP 2026「Agent 基金經理人」初賽程式碼。本文件對應複賽資格審查要求的 README 項目：
投資策略核心、投資組合建構與調整邏輯、技術架構與執行流程、使用之模型／工具／外部資料來源、Agent 自主決策機制。

> 一句話：每天晚上自動抓公開資料，在官方 150 檔股池內用五項因子等權評分，資金集中在分數最高的 10 檔，
> 由風控引擎換算成整張委託，產生 D-Plan、通過官方 schema 與本地規則驗證後才交付上傳。
> 人只負責「把官方資料包傳給 Agent」與「上傳 Agent 產出的 JSON」，不修改任何內容。

---

## 1. 投資策略核心

**主題**：投資營收成長、且股價已獲市場確認的台灣大型企業，於財報公布期間掌握獲利行情。

**理念**：月營收是台股最即時的基本面資訊。營收動能強、且股價同步走強的公司，在財報公布期間超額報酬最明顯；
營收弱但股價領先（沒有基本面支撐的漲幅）則避開。初賽期間（10/27–11/27）涵蓋 9、10 月營收與 Q3 財報公布期限。

**評分（五項百分位等權）**，程式：`src/strategy.py`（`factor_table`、`comp4_table`）、`backtest/strategies.py`（`Comp4Live.comp4_ft`）、`src/factors_live.py`

| # | 因子 | 定義 | 方向 |
|---|---|---|---|
| 1 | 營收動能 | 近 3 個月營收平均 ÷ 近 12 個月營收平均（依公司實際公布日可得） | + |
| 2 | 單月營收年增 | 最新月營收年增率 | + |
| 3 | 股價動能 | 60 日報酬 | + |
| 4 | 貼近一年高點 | 收盤 ÷ 252 日最高收盤 | + |
| 5 | core5 籌碼／營收複合 | 營收創高、營收 3v12、外資持股比率、集保人數 4 週變化（−）、券資比（−）五項百分位平均 | + |

合成分數後 1/3 的股票不持有。

**為什麼是規則型、不是黑盒模型**：開發期間在同一套比賽引擎、同一口徑下比較過 LightGBM、LiMT 等 ML 排序模型、
LLM 挖掘因子、因子正交化等 7 種以上方案，皆未勝過此五因子等權版本；規則型的每一筆決策都能回溯到具體數字，
方便驗證、重現與審查。比較結果見 `backtest/results/`（執行後產生）。

---

## 2. 投資組合建構與調整邏輯

程式：`src/strategy.py`（`Params`、`target_weights`）、`backtest/strategies.py`（`Base.maintain`、`RevConfirm.decide`）、`src/orders.py`（`make_orders`）

### 2.1 目標組合（第 1、11 個比賽日重算；10/27、11/10）

| 角色 | 檔數 | 目標權重 | 說明 |
|---|---|---|---|
| 核心 core | 10 | 各 9.5% | 分數最高的 10 檔 |
| 次高分 fill | 12 | 剩餘資金平均 | 分數第 11–22 名，補足持股 22 檔（官方 20–30，留 2 檔緩衝） |
| 台積電 | 0 | 0% | 刻意不設底倉，追求與大盤不同的超額報酬 |

候選需「近 5 日都有成交」；未來 5 個交易日內有現金增資除權（比賽無法認購）者不買、已持有則出清；
當日股數變動（分割、配股、減資）者當日不建倉。

### 2.2 非重算日（維護日）

預設零交易，只在下列情況動作（仍沿用最近一次的目標，不重新選股）：
- 任一持股以前日收盤計 > 9.8%（台積電 > 24.5%）→ 減碼回 9.5%（官方註 3：價格漂移超限 5 個交易日內須調整）
- 現金 > 6% → 把閒置現金補進有空間的持股
- 自我修復：持股數不在 21–29、核心缺漏、或有不在目標內的舊持股（例如換股日委託未成交）→ 補做

### 2.3 目標權重 → 整張委託（風控引擎）

| 規則 | 參數 | 目的 |
|---|---|---|
| 單檔規劃上限 | 9.5%（官方 10%） | 吸收成交均價→收盤的漂移 |
| **加碼後上限** | 8.33%（`buy_stress` 0.10） | 有買進的股票：假設該檔漲停、其餘全部跌停，交易後權重仍 ≤ 10%（平台以交易後當日價判定，超限則當日交易全部不成立） |
| 換手帶 | 1% NAV | 與現有部位差距 < 1% 不動，省手續費與證交稅 |
| 壓力現金 | 買單 +10%、賣單 −10% 估價後現金 ≥ 0 | 漲跌停價成交也不會現金為負 |
| 閒置現金回補 | 現金 > 6%（`cash_max_safe`）時補進離上限最遠的持股 | 提高資金使用效率 |
| 賣出上限 | ≤ 資料包庫存股數 | 避免賣超（整份 D-Plan 拒收） |

委託張數一律由 `src/rules.py` 的官方公式從 `decisions.target_weight` 反算（D-Plan 指南 ⑥）。

---

## 3. Agent 技術架構與執行流程

```
                ┌──────────── 每個交易日晚上（Windows 工作排程器）────────────┐
 官方資料包 ──► │ tg_dplan_bot.py   收資料包（15–21 點先存檔）                 │
 (Telegram)     │      │ 21:00 / 22:30 排程呼叫                                │
                │      ▼                                                       │
                │ live_run.py                                                  │
                │  1. 抓資料：FinLab、公開資訊觀測站營收快照、TEJ 匯出（選用）│
                │  2. 對帳：官方資料包 vs 自記帳（ledger）→ 以官方為準         │
                │  3. 交叉比對：收盤（FinLab vs 證交所/櫃買）、營收（三源）     │
                │  4. 決策：Comp4Live（評分→目標權重 或 維護）                 │
                │  5. 委託：orders.make_orders（風控）→ 官方公式                │
                │  6. 報告：dplan.py 產生 D-Plan v4.3（事實→推論→決策→委託）    │
                │  7. 驗證：官方 JSON schema ＋ verify_dplan_local.py            │
                │     有任何錯誤 → 只寫 *_REJECTED.json、不交付                  │
                │  8. 封存：程式碼雜湊 code_version ＋ ops/archive/<ver>.zip     │
                └──────────────────────────────────────────────────────────────┘
                       │ D-Plan JSON ＋ 摘要（委託、現金、Active Share、比對結果）
                       ▼
                 Telegram 群組 → 隊員於 08:55 前原檔上傳、按送出
```

| 排程 | 時間 | 內容 |
|---|---|---|
| esun_aicup_bot | 開機常駐 | 收資料包、回傳 D-Plan |
| esun_aicup_etf | 07:30、20:00 | 爬主動 ETF 每日持股（Active Share 檢核用） |
| esun_aicup_auto | 21:00 | 用已收到的官方資料包產生次日 D-Plan（未收到則用自記帳產生備援版） |
| esun_aicup_auto_final | 22:30 | 補跑（已送出官方版則跳過） |
| esun_aicup_remind | 08:00 | 提醒上傳截止時間與 email 備援 |

設定方式見 `ops/setup_schedule_bot.cmd`、`ops/setup_schedule_scrape.cmd`。

### 主要檔案

| 檔案 | 職責 |
|---|---|
| `src/strategy.py` | 參數 `Params`、因子表、分類、目標權重 |
| `src/factors_live.py` | core5 因子每日重算 |
| `src/revenue.py` | 月營收可得性（觀測站快照 > TEJ 發布日 > FinLab 申報期限日） |
| `src/orders.py` | 目標權重 → 整張委託（壓力現金、加碼上限、換手帶、現金回補） |
| `src/rules.py` | 官方規則常數、官方下單公式、結算與違規判定 |
| `src/dplan.py` | D-Plan v4.3 產生（模板文字＋引用鏈） |
| `src/verify_dplan_local.py` | 本地驗證器（官方 schema＋指南自我檢查 8 項） |
| `src/datapack.py`、`src/ledger.py` | 官方資料包讀取、自記帳 |
| `src/crosscheck.py` | 資料雙來源交叉比對 |
| `backtest/live_run.py` | 每日主流程 |
| `backtest/strategies.py` | 策略插件（`Comp4Live`） |
| `backtest/engine.py` | 比賽規則回測引擎（與實盤共用規則與下單程式） |
| `backtest/data.py`、`backtest/seasonal.py` | 資料載入 |
| `backtest/tg_dplan_bot.py` | Telegram 收發與排程入口 |
| `backtest/tej_rev.py` | TEJ 營收匯出檔併入（選用第三比對源） |
| `backtest/rt_tests.py` | 回歸測試 |

---

## 4. 使用之模型、工具及外部資料來源

**模型**：每日決策不使用大型語言模型。D-Plan 的 `agent_metadata` 申報 `model_provider: other`、
`model_version: rule-template-v1`：決策＝因子規則＋風控引擎，報告文字＝程式模板（數字、引用、委託全部由程式填入）。

**外部資料**（決策只使用交易日 T−1 收盤後（含）已公開的資料）：

| 資料 | 來源 | 用途 |
|---|---|---|
| 收盤價、成交金額／股數（成交均價） | FinLab（付費授權） | 因子、下單估價 |
| 官方收盤價 | 證交所 MI_INDEX、櫃買 dailyQuotes（免金鑰） | 收盤雙來源比對 |
| 月營收 | FinLab `monthly_revenue`；公開資訊觀測站（mopsov.twse.com.tw）每日快照；TEJ PRO 匯出（選用） | 營收因子、公布日可得性、三源比對 |
| 外資持股、融資融券、集保人數 | FinLab | core5 |
| 除權息、現金增資、分割 | FinLab | 公司行動處理、現增避開 |
| 主動 ETF 每日持股 | FinLab `tw_active_etf_holdings_daily`＋MoneyDJ 爬蟲 | Active Share 檢核（≥15%） |
| 持股、現金、前日淨值 | 官方 DataPack | 下單基準（與自記帳對帳） |

**工具／套件**：Python 3.11、pandas 3.0.3、numpy 2.4.6、requests 2.33.0、finlab 2.0.14、jsonschema 4.26.0、python-dotenv 1.2.2（`requirements_live.txt`）。

---

## 5. Agent 自主決策機制

- **每日決策全自動**：選股、權重、委託張數、報告內容全部由程式依規則產生；沒有任何人工指定個股或張數的介面。
- **人工步驟只有兩個**：(1) 把官方 DataPack 傳給 Telegram bot；(2) 把 bot 回傳的 D-Plan JSON 原檔上傳並按送出。
  bot 訊息明示「直接上傳後台（不要開啟修改）」。
- **自我檢核後才交付**：官方 schema＋本地驗證器任何一項不過，就不產生正式檔（`*_REJECTED.json`、exit code 2）。
- **自我修復**：換股日委託未執行、交易被作廢、持股數異常時，次日自動補做；平台作廢規則也在自記帳中模擬。
- **可追溯**：每份 D-Plan 的 `agent_metadata.code_version` ＝ 決策相關程式檔的 sha256 前 12 碼，
  對應程式碼封存於 `ops/archive/<code_version>.zip`；依 D-Plan 撰寫指南 v4.3「改參數就是改版」，參數調整一律換新版本識別。

---

## 6. 版本與變更紀錄

| 交易日 | code_version | 備註 |
|---|---|---|
| 2026-10-27 | sha256:3bb9cba616b1 | 開賽版本 |
| 2026-10-28 | sha256:3bb9cba616b1 | |
| 2026-10-29 | sha256:94e348a8b77e | 見下方 10/28 兩項變更 |

（完整對照表由 `python -X utf8 backtest/version_table.py` 從 `ops/live_state.json` 產生）

| 日期 | 變更 | 依據 |
|---|---|---|
| 2026-10-28 | `orders.SafeParams.buy_stress` 0 → 0.10（有買進的股票交易後權重 ≤ 8.33%） | 10/28 平台以交易後當日價判定加碼超限（1815 交易後 10.08%）→ 當日交易不成立。修正後即使該檔漲停、其餘跌停也不超過 10% |
| 2026-10-28 | `orders.SafeParams.cash_max_safe` 0.15 → 0.06（現金 > 6% 補進持股） | 上項修正後核心股補不滿、現金卡在 10–12%。回測（`backtest/cashfill_1028.py`，平台判定口徑）165 個 24 日窗 0 次作廢，2013–22／2023+ 兩期皆勝 |

兩項皆為風控／資金配置參數；選股因子、核心檔數、持股檔數與公開說明書一致。

---

## 7. 重現方式

```
pip install -r requirements_live.txt
copy .env.example .env        # 填入自己的 FinLab token、Telegram bot（選用）
cd backtest
python -X utf8 rt_tests.py                                     # 回歸測試
python -X utf8 live_run.py --datapack ../ops/datapack/2026-10-29.json --no-refresh   # 用當日資料包重產 D-Plan
```

- FinLab 資料為付費授權，程式碼包不附資料；需自行以 FinLab 帳號下載（程式首次執行會自動抓取並快取）。
- 要重現某一天的 D-Plan：解開 `ops/archive/<該日 code_version>.zip` 覆蓋 `src/`、`backtest/` 對應檔，再用當日資料包執行。
- 回測引擎：`backtest/engine.py`；正式策略比較與晉級機率實驗見 `backtest/tail_eval.py`、`backtest/rules1005_eval.py`、`backtest/cashfill_1028.py`。

---

## 8. 已知限制

- 不持有台積電：台積電單月大漲時會明顯落後 0050，這是刻意承擔的分歧。
- 財報季以外的月份超額不明顯；初賽期間涵蓋 Q3 財報期限，對本策略有利。
- 2023 年起的回測期間與因子挑選期重疊，數字偏樂觀；2013–2022 的結果較為乾淨。
- 主辦方「以 18:30 市場資訊結算」後，資料包需於 19:00 後下載；本系統 21:00 才產生 D-Plan。
