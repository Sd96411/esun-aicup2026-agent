"""每日版本對照表：交易日 → D-Plan 內的 code_version → 封存 zip 是否存在。
資料來源以實際 D-Plan 檔為準（ops/dplan），live_state.json 的 history 交叉核對。
用法：python -X utf8 version_table.py → ops/VERSIONS.md（不在 code_version 雜湊範圍內，改它不換版）
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OPS = ROOT / "ops"


def main():
    hist = json.loads((OPS / "live_state.json").read_text(encoding="utf-8")).get("history", {})
    rows = ["| 交易日 | code_version | 封存 zip | live_state 一致 |", "|---|---|---|---|"]
    bad = 0
    for f in sorted((OPS / "dplan").glob("D-Plan_*_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        T, ver = d["trade_date"], d["agent_metadata"]["code_version"]
        z = OPS / "archive" / f"{ver.replace(':', '_')}.zip"
        ok_z, ok_h = z.exists(), hist.get(T) == ver
        bad += (not ok_z) + (not ok_h)
        rows.append(f"| {T} | {ver} | {'✅' if ok_z else '❌ 缺'} | {'✅' if ok_h else '❌ ' + str(hist.get(T))} |")
    sup = sorted((OPS / "dplan_superseded").glob("D-Plan_*.json")) if (OPS / "dplan_superseded").exists() else []
    if sup:
        rows += ["", "未繳交（當晚被取代）的版本：", ""]
        for f in sup:
            d = json.loads(f.read_text(encoding="utf-8"))
            rows.append(f"- {f.name}：{d['agent_metadata']['code_version']}")
    rows += ["", "補充：`backtest/tej_rev.py`（10/20 後未修改）、`backtest/tg_dplan_bot.py`（收發，不影響決策）不在雜湊範圍，副本見 `ops/archive_supplement/`。"]
    (OPS / "VERSIONS.md").write_text("# 每日 D-Plan 版本對照\n\n" + "\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))
    print("問題數", bad)


if __name__ == "__main__":
    main()
