"""規則踩線測試 + 合成行情手算對帳。執行：python -X utf8 -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from rules import FEE, INIT_CASH, TAX, active_share, judge  # noqa: E402
from data import Market  # noqa: E402
import engine  # noqa: E402

U = {f"{1100 + i}" for i in range(40)} | {"2330"}


def port(n, w_each, extra=None):
    """n 檔、每檔權重 w_each（股價 100），其餘現金；NAV=1e9。"""
    sh = {f"{1100 + i}": w_each * 1e9 / 100 for i in range(n)}
    if extra:
        sh.update(extra)
    cash = 1e9 - sum(s * 100 for s in sh.values())
    close = {c: 100.0 for c in sh}
    return sh, cash, close


class TestRules(unittest.TestCase):
    def j(self, sh, cash, close, bought=(), drift=None):
        return judge(sh, cash, close, set(bought), U, drift or {}).violations

    def test_n_holdings(self):
        for n, ok in [(19, False), (20, True), (30, True), (31, False)]:
            sh, cash, cl = port(n, 0.8 / n)
            self.assertEqual(not self.j(sh, cash, cl), ok, n)

    def test_cash(self):
        sh, cash, cl = port(20, 0.0376)            # 現金 24.8% 合法
        self.assertFalse(self.j(sh, cash, cl))
        sh, cash, cl = port(20, 0.0375)            # 現金剛好 25% → 合法（1005 更新：≤ 25%）
        self.assertFalse(any("cash_ratio" in v for v in self.j(sh, cash, cl)))
        sh, cash, cl = port(20, 0.0374)            # 現金 25.2% → 違規
        self.assertTrue(any("cash_ratio" in v for v in self.j(sh, cash, cl)))
        sh, cash, cl = port(20, 0.0501)            # 現金為負
        self.assertTrue(any("cash_negative" in v for v in self.j(sh, cash, cl)))

    def test_tsmc_cap(self):
        sh, cash, cl = port(20, 0.035, {"2330": 0.25 * 1e9 / 100})
        self.assertFalse(self.j(sh, cash, cl, bought={"2330"}))
        sh, cash, cl = port(20, 0.035, {"2330": 0.2501 * 1e9 / 100})
        self.assertTrue(self.j(sh, cash, cl, bought={"2330"}))

    def test_drift_grace(self):
        sh, cash, cl = port(20, 0.045)
        sh["1100"] = 0.105 * 1e9 / 100
        cash = 1e9 - sum(s * 100 for s in sh.values())
        self.assertTrue(self.j(sh, cash, cl, bought={"1100"}))           # 加碼造成 → 當日
        drift = {}
        for d in range(1, 7):                                              # 漂移：第 6 日才記
            st = judge(sh, cash, cl, set(), U, drift)
            drift = st.drift_over
            self.assertEqual(bool(st.violations), d >= 6, d)

    def test_outside_universe(self):
        sh, cash, cl = port(20, 0.04, {"9999": 1000})
        cl["9999"] = 100.0
        self.assertTrue(any("outside" in v for v in self.j(sh, cash, cl)))

    def test_active_share(self):
        p = {f"{1100 + i}": 0.05 for i in range(10)}
        self.assertAlmostEqual(active_share(p, dict(p), False), 0.0)
        self.assertAlmostEqual(active_share(p, {f"{1200 + i}": 0.05 for i in range(10)}, True), 1.0)


def synth_market():
    """3 日、21 檔（2330+20 檔），價格固定可手算；第 2 日 1100 除息 2 元。"""
    days = pd.bdate_range("2030-01-01", periods=4)
    cols = ["2330"] + [f"{1100 + i}" for i in range(20)]
    close = pd.DataFrame(100.0, index=days, columns=cols)
    close.loc[days[2]:, "1100"] = 98.0        # 除息後
    vwap = close.copy()
    vwap.loc[days[1], :] = 101.0              # 第 1 個比賽日 VWAP 101
    ev = pd.DataFrame([(days[2], "1100", 1.0, 2.0, "tse_cash")], columns=["date", "sid", "mult", "cash", "kind"])
    mv = pd.DataFrame(1e9, index=days, columns=cols)
    return Market(close=close, vwap=vwap, amount=close * 0, mv=mv,
                  market={c: "sii" for c in cols}, category={c: "x" for c in cols},
                  events=ev, etf_hold=pd.DataFrame(columns=["date", "etf", "sid", "weight"]))


class BuyOnce:
    mode = "lots"

    def decide(self, ctx):
        if ctx.day_no == 1:
            return {c: 400 for c in ctx.universe}     # 21 檔 × 400 張 × 101 元
        return None


class TestHandCalc(unittest.TestCase):
    def test_nav(self):
        m = synth_market()
        r = engine.run(m, BuyOnce(), m.days[1], n_days=3, universe=list(m.close.columns), check_as=False)
        buy = 21 * 400 * 1000 * 101.0
        cash1 = INIT_CASH - buy - buy * FEE
        nav1 = cash1 + 21 * 400 * 1000 * 100.0
        self.assertAlmostEqual(r.daily["nav"].iloc[0], nav1, places=2)
        nav2 = cash1 + 20 * 400 * 1000 * 100.0 + 400 * 1000 * 98.0      # 除息日 NAV 不含股息
        self.assertAlmostEqual(r.daily["nav"].iloc[1], nav2, places=2)
        self.assertAlmostEqual(r.accrued_div, 400 * 1000 * 2.0, places=2)
        self.assertAlmostEqual(r.final_nav, nav2 + 800_000, places=2)  # 期末加回
        self.assertEqual(r.warnings, 0)

    def test_violation_voids_trades(self):
        class Over:
            mode = "lots"

            def decide(self, ctx):   # 第 1 日只買 19 檔 → 違規作廢、仍是全現金
                return {c: 100 for c in ctx.universe[:19]} if ctx.day_no == 1 else None
        m = synth_market()
        r = engine.run(m, Over(), m.days[1], n_days=3, universe=list(m.close.columns), check_as=False)
        self.assertEqual(r.warnings, 3)            # 第 1 日違規；之後全現金也違規（現金 100%）
        self.assertAlmostEqual(r.daily["nav"].iloc[0], INIT_CASH)
        self.assertIsNotNone(r.disqualified)


class TestOfficialFormula(unittest.TestCase):
    def test_formula_and_roundtrip(self):
        from rules import official_orders, weights_for_lots
        # 指南公式：floor(0.0912 × 1e9 ÷ 1000 ÷ 1000) × 1000 − 50,000 = 91,000 − 50,000
        self.assertEqual(official_orders({"2454": 0.0912}, {"2454": 50_000}, 1e9, {"2454": 1000.0}), {"2454": 41})
        self.assertEqual(official_orders({"2454": 0.0}, {"2454": 50_000}, 1e9, {"2454": 1000.0}), {"2454": -50})
        lots = {"2330": 87, "2454": 1, "1101": 0}
        pc = {"2330": 2501.0, "2454": 1337.5, "1101": 23.45}
        w = weights_for_lots(lots, 987_654_321.0, pc)
        self.assertEqual(official_orders(w, {}, 987_654_321.0, pc), {"2330": 87, "2454": 1})

    def test_no_vwap_unfilled(self):
        m = synth_market()
        m.vwap.loc[m.days[1], "1105"] = float("nan")          # 1105 首日無成交價
        r = engine.run(m, BuyOnce(), m.days[1], n_days=3, universe=list(m.close.columns), check_as=False)
        self.assertNotIn("1105", set(r.trades["sid"]))
        self.assertTrue(any("無成交價" in l for l in r.log))


class TestRules1005(unittest.TestCase):
    """主辦方 1005 更新：規劃時合規、價格波動造成的超限有 5 日寬限；配股股數延後至期末。"""

    def _mkt(self, days=10):
        d = pd.bdate_range("2030-01-01", periods=days)
        cols = ["2330"] + [f"{1100 + i}" for i in range(21)]
        close = pd.DataFrame(100.0, index=d, columns=cols)
        return d, cols, close

    def _m(self, close, ev=None):
        cols = list(close.columns)
        ev = ev if ev is not None else pd.DataFrame(columns=["date", "sid", "mult", "cash", "kind"])
        return Market(close=close, vwap=close.copy(), amount=close * 0, mv=pd.DataFrame(1e9, index=close.index, columns=cols),
                      market={c: "sii" for c in cols}, category={c: "x" for c in cols}, events=ev,
                      etf_hold=pd.DataFrame(columns=["date", "etf", "sid", "weight"]))

    def test_planned_ok_then_price_drift_gets_grace(self):
        d, cols, close = self._mkt(10)
        close.loc[d[1]:, "1100"] = 115.0          # 建倉當天收盤大漲 15%（VWAP 仍 100）
        m = self._m(close)
        m.vwap.loc[d[1], "1100"] = 100.0

        class Buy:
            mode = "lots"

            def decide(self, ctx):
                if ctx.day_no == 1:               # 1100 規劃 9.5%（前收 100、NAV 10 億）→ 950 張；其餘各 4%
                    return {"1100": 950, **{c: 400 for c in ctx.universe if c != "1100"}}
                return None
        r = engine.run(m, Buy(), d[1], n_days=8, universe=cols, check_as=False)
        w = r.daily["max_w"]
        self.assertGreater(w.iloc[0], 0.10)                       # 收盤確實超過 10%
        warn_days = list(r.daily.index[r.daily.warn])
        self.assertEqual(warn_days[:1], [d[6]], r.log)              # 第 1–5 日寬限，第 6 日才警告

    def test_stock_dividend_deferred(self):
        d, cols, close = self._mkt(6)
        close.loc[d[3]:, "1100"] = 100 / 1.1      # 配股 10%：除權後價格 ÷1.1
        ev = pd.DataFrame([(d[3], "1100", 1.1, 0.0, "otc_div")], columns=["date", "sid", "mult", "cash", "kind"])
        m = self._m(close, ev)

        class Buy:
            mode = "lots"

            def decide(self, ctx):
                return {c: 400 for c in ctx.universe} if ctx.day_no == 1 else None
        r = engine.run(m, Buy(), d[1], n_days=5, universe=cols, check_as=False)
        nav_last = r.daily["nav"].iloc[-1]
        self.assertAlmostEqual(r.final_nav - nav_last, 400 * 1000 * 0.1 * (100 / 1.1), places=2)   # 期末補回配股 40 張的市值
        self.assertEqual(r.warnings, 0)


class TestBuyCap(unittest.TestCase):
    def test_buy_cap_survives_limit_up(self):
        from orders import SafeParams, buy_cap
        for code, hard in [("2330", 0.25), ("2454", 0.10)]:
            w = buy_cap(code, SafeParams(buy_stress=0.10))       # 壓力公式本身仍正確（可選用）
            self.assertLessEqual(1.1 * w / (1.1 * w + 0.9 * (1 - w)), hard + 1e-12)
            self.assertLessEqual(buy_cap(code, SafeParams()), hard)   # 1005 預設：規劃權重不超過官方上限


class TestCorporateAction(unittest.TestCase):
    def test_split_day_no_spurious_trade(self):
        """審查發現：分割日股數已×4、前收卻未調整 → 下單器誤判權重而亂交易/超限。"""
        days = pd.bdate_range("2030-01-01", periods=70)
        cols = ["2330"] + [f"{1100 + i}" for i in range(21)]
        close = pd.DataFrame(100.0, index=days, columns=cols)
        close.loc[days[62]:, "1100"] = 25.0                     # 1 拆 4
        ev = pd.DataFrame([(days[62], "1100", 4.0, 0.0, "par_value_change_tse")],
                          columns=["date", "sid", "mult", "cash", "kind"])
        m = Market(close=close, vwap=close.copy(), amount=close * 0, mv=pd.DataFrame(1e9, index=days, columns=cols),
                   market={c: "sii" for c in cols}, category={c: "x" for c in cols}, events=ev,
                   etf_hold=pd.DataFrame(columns=["date", "etf", "sid", "weight"]))

        class Fixed:
            def decide(self, ctx):
                return {"2330": 0.2, "1100": 0.09, **{c: 0.03 for c in ctx.universe[2:]}}
        r = engine.run(m, Fixed(), days[60], n_days=5, universe=cols, check_as=False)
        self.assertEqual(r.warnings, 0, r.log)
        t = r.trades[(r.trades.sid == "1100") & (r.trades.date == days[62])]
        self.assertTrue(t.empty, t)


if __name__ == "__main__":
    unittest.main()
