# D-Plan v4.3 範本（comp4 台積 0%＋核心 10 檔，2026-10-14 產出）

三份都由 `src/dplan.py` 自動產生，通過官方 schema（`docs/1013update/D-Plan.schema_v4.3.json`）與本地驗證器（`src/verify_dplan_local.py`），0 錯。

| 檔 | 情境 | 決策 | 不動 | 委託 | 姿態 |
|---|---|---|---|---|---|
| 範本1_首日建倉_…2026-10-27.json | 開賽首日、全現金（資料到 2026-10-06 的預演，正式版 10/26 晚用最新資料重算） | 22 BUY | 0 | 22 | increase，現金區間 7.7–13.7% |
| 範本2_維護日_…2025-10-29.json | 非調整日：3 檔核心漲超 9.5% 減碼回目標 | 3 TRIM | 19 | 3 | hold |
| 範本3_換股日_…2025-11-10.json | 第 11 日重算目標：出清跌出名單者、核心換股 | 14 | 12 | 14 | reduce（先賣，隔日再買足；見下） |

範本 2、3 取自 2025 比賽季空跑（`backtest/dryrun/2025-10-27_comp4/`，24 日全部 0 錯、記帳與引擎差 0 元）。

## 每日流程（10/26 19:30 起，每個交易日 08:55 前）

1. **下載資料包**（參賽者後台 → 文件繳交 → 下載資料包），存成 `ops/datapack/<trade_date>.json`
   - `src/datapack.py`：`load()` 讀持股、現金、前日淨值（`nav_tradable`，**不是 aum**）
   - `missing` 含 `prev_settlement` → 丟 `DataPackNotReady`，等結算產生再下載；**不要**拿自記帳硬交
   - `reconcile()` 對自記帳；有差異以官方為準
2. **抓 T−1 資料**（FinLab：收盤、月營收、外資持股、集保、融資券）→ comp4 分數
3. **決策**：第 1／11／21 個比賽日重算目標；其餘日只做維護（漲超 9.5% 減碼、閒置現金補回、停牌／現增除權處理）
4. **產 D-Plan**：`dplan.build()` → `verify_dplan_local.verify()` 0 錯才存檔
5. **（選用）LLM 改寫文字**：只能改 `statement`／`logic`／`counter_evidence`／`conclusion`／`reason`，
   **不得改任何 id、引用、數字、target_weight、orders**；改完重跑 verify
6. 上傳；檔名 `D-Plan_<team_id>_<trade_date>.json`，同日重繳用同檔名

## 看範本時注意

- **orders 一律由官方公式從 target_weight 反算**（`derivation_detail` 有算式），不可手調
- **posture 由委託推得**：淨買賣 ≤2% 淨值＝hold；現金區間＝估計委託後現金比 ±3%，上限 20%（官方 25% 留緩衝）
- **換股日 reduce、隔日 increase**：壓力現金規則（最大一筆賣單假設不成交、停牌股賣單不計）讓買單有時延到隔日，
  避免「賣單沒成交、買單成交 → 現金為負 → 整批作廢」。這是設計，不是錯
- **補檔數的 1 張持股**（stub）：持股須 20–30 檔，用每張最便宜、近期有成交的名單內個股補足，影響 <0.5% 淨值
- **funding_for 目前不標**：comp4 的賣出都是訊號驅動（排序跌出名單、權重超標），沒有「為了買別檔而騰錢」的賣出；
  指南規定沒有資金缺口就不要標
- **agent_metadata.model_provider＝other、model_version＝rule-template-v1**：決策全由程式產生、未接 LLM。
  若決定接 LLM 改寫文字，要改成實際的 provider／model，並記錄 tokens

## 已知風險（都已處理，記在這裡供核對）

| 風險 | 處理 |
|---|---|
| 賣超（C13）整份拒收 | 賣出股數以資料包 `holdings[].shares` 為上限；應收配股不可賣 |
| 首日被作廢 → 死亡螺旋 | 首日留 ~10% 現金、最大一筆賣單視為不成交 |
| 單檔漲超 10% | 規劃時 ≤9.5%；漂移超限有 5 日寬限，維護日會減碼 |
| Active Share < 15% 連 2 日 | 目前最低約 33%；每日用最新主動 ETF 持股檢核 |
| 缺均價（停牌） | 該檔委託被排除、其餘照常；停牌股賣單不計入可用資金 |
