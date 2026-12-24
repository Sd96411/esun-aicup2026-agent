# 初賽機制回測系統

照比賽辦法第六節＋D-Plan 撰寫指南 v4.2 模擬：T−1 晚上決策 → **官方公式算委託** → T 日 VWAP 成交 → T 收盤估值 → 結算檢查 → 違規作廢／警告／失格。

**下單路徑（指南 ⑥，不可手調）**：策略給目標權重 → `orders.make_orders` 規劃張數（緩衝、換手帶、壓力現金）
→ `rules.weights_for_lots` 反推每檔 `target_weight` → `rules.official_orders` 用官方公式
`floor(w × 前日淨值 ÷ 前日收盤 ÷ 1000) × 1000 − 目前持股` 重算委託。引擎會比對兩者，不一致會寫 log。
所以每日管線可以照抄這條路：D-Plan 的 decisions 填反推的 target_weight，orders 一定和計畫一致。

## 檔案
| 檔 | 內容 |
|---|---|
| `../src/rules.py` | 官方規則常數、結算 `judge()`、Active Share（回測與每日管線共用）|
| `../src/orders.py` | 目標權重 → 整張張數（SAFE 緩衝、換手帶、壓力現金）＋ `pretrade_check` |
| `data.py` | FinLab → `cache/market.pkl`；公司行動事件表；`build_universe`（150 檔）、`pit_universe`（歷史視窗）|
| `engine.py` | 逐日模擬 `run(m, strategy, start, n_days=24)` → `Result` |
| `strategies.py` | 範例插件：`cap_weight`／`beta_core`／`laggard`（補漲原型）|
| `windows.py` | rolling 24 日視窗批次、隨機對手場百分位、漂移緩衝校準 → `results/` |
| `tests/test_engine.py` | 規則踩線＋合成行情手算對帳 |
| `longrun.py` | 2015 起連續回測（股池每季滾動、股息入現金、零股折現）vs 0050 總報酬 → `results/longrun_*` |
| `build_report.py` | longrun 輸出 → `results/longrun_report.html` |

## 用法（在本目錄）
```
python -X utf8 data.py --refresh          # 更新資料快取
python -X utf8 -m unittest discover -s tests
python -X utf8 windows.py                 # 全部策略、2015 起每 5 日一窗（PIT 股池）
python -X utf8 windows.py --universe official   # 官方 150 檔對照
python -X utf8 windows.py --strategies laggard --since 2023-01-01 --step 1
```
單一視窗：
```python
import data, engine, strategies as S
m = data.load()
r = engine.run(m, S.Laggard(), "2025-10-27")      # universe 預設 PIT；也可傳官方 150 檔 list
r.daily; r.final_nav; r.warnings; r.log
```

## 寫新策略
```python
class MyStrat(S.Base):          # 繼承 Base 就有：第 1 天建倉、每 rebalance_every 天調整、stub 補檔數、漂移維護
    name = "my"
    def pick(self, ctx):        # 回傳衛星持股代號（2330 由 Base 自動放 22.5%）
        c = ctx.hist("close", 60)[ctx.universe]     # 只會拿到 ≤ T−1 的資料
        return list((c.iloc[-1] / c.iloc[0]).nlargest(8).index)
S.ALL["my"] = MyStrat
```
或直接實作 `decide(ctx)`：回傳 `{代號: 目標權重}`；`None`＝零交易；設 `mode="lots"` 則回傳 `{代號: 張數增減}`（繞過下單器，可用來測違規）。

## 模擬口徑與已知近似（未確認項以官方公告為準）
| 項目 | 口徑 |
|---|---|
| 成交價 | `成交金額/成交股數`；**當日無成交價 → 委託不成交**（指南 ⑥）|
| 委託 | 官方公式；前日淨值＝自行記帳（Σ前日股數×交易所前收＋現金，不含帳外股息）；持股含配股零股時只對整張部分下單（**官方處理未確認**）|
| 賣超 | C13：**整份 D-Plan 拒收**＝視同未繳交 → 記警告、零交易 |
| 公司行動當日 | 官方公式用未調整前收。**純現金除息照常交易**（反推權重仍精確還原張數，宣告權重只被殖利率放大一點）；**股數變動（分割／配股／減資）**時宣告權重會被放大 mult 倍 → 只允許出清，其餘移到 no_trade；下單器把該檔視為凍結、不計入資金來源 |
| 費用 | 手續費 0.1425% 雙邊、證交稅 0.3% 賣方；不取整（**取整規則未確認**）|
| 除息 | 帳外累積 `accrued_div`，期末才加回（註1）；期間 NAV、現金比例都不含 |
| 配股／分割／減資 | 股數 × (前收/參考價)；上市「權息」混合無法拆現金 → 全當配股（NAV 會略高估該日）；減資退現不退錢（以參考價計價值守恆）|
| 公司行動日 | 前收換算成參考價後才給策略／下單器（與調整後股數同口徑）；事件日落在颱風假 → 對齊下一個交易日 |
| 漂移超限 | 註3：當日有買進該檔→當日警告；純價格漂移→連續第 6 日仍超才警告 |
| 檔數 | 股數 > 0 都算（含配股零股）|
| 違規 | 記警告、當日交易作廢、以前一日組合（已含公司行動）＋當日收盤計 NAV |
| Active Share | 只比官方 30 檔列表（`../data/active_etf_list.csv`）；**FinLab 只有其中 18 檔的持股，缺 00982A、00992A 等 12 檔**。每檔主動 ETF × 兩種口徑（占 NAV／前 10 大正規化）取最小；連 2 日 < 20% 標記失格。FinLab 只有 2026-09-19 起 20 檔 → **歷史視窗一律用最早快照當代理**（2026 的 ETF 持股套到 2015 年行情，只能看結構性重疊，不是真實歷史）|
| 股池 | `--universe pit`（預設）：歷史視窗用當時市值重建（開賽月往前 3 個月的月底）。此方法重建 2026/7/31 與官方名單重疊 **147/150**。`--universe official`：官方 150 檔（`../data/universe_150.csv`）套用所有視窗，有存活偏差，只當對照 |
| 流動性 | 官方「全數成交於 VWAP」→ 無衝擊成本，回測不加流動性濾網（這裡比實盤寬鬆是規則本身）|

## 已知機制陷阱（測試已覆蓋）
- **首日被作廢＝死亡螺旋**：作廢後仍是 100% 現金 → 每天違反現金 < 25% → 3 天失格。首日下單必須 100% 確保合法。
- **加碼當日超限不給寬限**（註3）：買到 9% 的那檔當天漲停、大盤跌 1% → 收盤 >10% 當天記警告。
  修正前 beta_core 每 50 個視窗約 1 次。下單器現在對「有買進的檔」用壓力上限 8.33%（2330 為 21.4%），
  只持有不加碼的部位仍可漂到 9%＋靠 5 日寬限。
- **不成交會連鎖違規**：停牌／合併下市中的股票（例：2888 新光金併入台新前）下單不成交 → 檔數跌破 20、現金衝破 25%。
  策略一律只從 `ctx.tradable()`（近 5 日都有成交）挑股，目標檔數 22（留 2 檔緩衝）。
- **股數變動日不能建倉／調整**（只能出清）：`ctx.events_today`（事前公告、T−1 已知）列出當日股數會變動的代號，
  Base 建倉時自動避開、隔天補。曾踩過：換股日要賣的那檔剛好是事件日 → 賣單被擋、買單照下 → 現金變負。
  修法是下單器 `frozen=` 先把它凍結再算現金。
- **臨時停牌讓賣單不成交**（例：6919 康霈 2025-07-15，前 5 日都正常）：換股的賣單沒成交、買單照下 → 現金變負。
  壓力現金預設假設「最大一筆賣單不成交」（`SafeParams.sell_fail_worst`）。
- 現金上限是**嚴格小於** 25%。
- 賣超過持有張數視同違規（等同放空）；減資當天持股變少，前一晚依舊張數下的賣單可能變超賣。
