"""D-Plan 驗證器負向測試：故意改壞，必須被抓到。依賴 dryrun/2025-10-27_comp4 的產出（先跑 dryrun_dplan.py --start 2025-10-27）與 ledger 重建。"""
import copy
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from verify_dplan_local import verify  # noqa: E402

D = HERE.parent / "dryrun" / "2025-10-27_comp4"


def base():
    """第 1 天：空倉、10 億現金，前收從 orders 反推不到 → 用 observations 裡的 close。"""
    f = sorted(D.glob("D-Plan_*.json"))[0]
    doc = json.loads(f.read_text(encoding="utf-8"))
    pc = {}
    for o in doc["observations"]:
        t = o["statement"][:4]
        if "close" in o["values"] and t.isdigit():
            pc[t] = o["values"]["close"]
    return doc, {}, 1e9, pc, 1e9, set(pc), f


@unittest.skipUnless(D.exists(), "先跑 dryrun_dplan.py")
class TestVerifyCatches(unittest.TestCase):
    def setUp(self):
        self.doc, self.sh, self.nav, self.pc, self.cash, self.uni, self.f = base()

    def run_v(self, doc, path=None, sh=None):
        return verify(doc, sh if sh is not None else self.sh, self.nav, self.pc, self.cash, self.uni, path or self.f)

    def test_clean_passes(self):
        self.assertEqual(self.run_v(self.doc), [])

    def test_hand_edited_order(self):
        d = copy.deepcopy(self.doc); d["orders"][0]["shares"] += 1000
        self.assertTrue(any("官方公式" in e for e in self.run_v(d)))

    def test_broken_ref(self):
        d = copy.deepcopy(self.doc); d["decisions"][0]["inference_refs"] = ["I999"]
        self.assertTrue(any("inference_refs" in e for e in self.run_v(d)))

    def test_leading_zero_id(self):
        d = copy.deepcopy(self.doc); d["sources"][0]["source_id"] = "S01"
        self.assertTrue(any("source_id" in e for e in self.run_v(d)))

    def test_posture_mismatch(self):
        d = copy.deepcopy(self.doc); d["market_view"]["posture"]["net_exposure_intent"] = "reduce"
        self.assertTrue(any("posture" in e for e in self.run_v(d)))

    def test_cash_range_mismatch(self):
        d = copy.deepcopy(self.doc); d["market_view"]["posture"]["target_cash_pct_range"] = [0.2, 0.24]
        self.assertTrue(any("宣告區間" in e for e in self.run_v(d)))

    def test_missing_coverage(self):
        sh = {"2330": 1000.0}; self.pc.setdefault("2330", 1000.0)
        d = copy.deepcopy(self.doc)
        d["decisions"] = [x for x in d["decisions"] if x["ticker"] != "2330"]
        d["orders"] = [x for x in d["orders"] if x["ticker"] != "2330"]
        self.assertTrue(any("未交代" in e for e in self.run_v(d, sh=sh)))

    def test_bad_filename(self):
        self.assertTrue(any("檔名" in e for e in self.run_v(self.doc, path=Path("D-Plan_X_2025-10-27.json"))))

    def test_oversell(self):
        d = copy.deepcopy(self.doc)
        d["decisions"][0]["action"] = "SELL_ALL"
        self.assertTrue(self.run_v(d))


if __name__ == "__main__":
    unittest.main()

