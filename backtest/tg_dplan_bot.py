"""比賽每日 Telegram bot：收資料包 → 跑 live_run → 回傳 D-Plan 檔與摘要。人只負責下載資料包與上傳、按「送出繳交」。

用法：
  python -X utf8 tg_dplan_bot.py                 # 常駐（開機排程啟動），長輪詢收訊息（官方資料包→對帳＋重產）
  python -X utf8 tg_dplan_bot.py --auto          # 21:00 排程：自動模式，用自記帳產生下一個交易日的 D-Plan 發到群組
  python -X utf8 tg_dplan_bot.py --auto --final  # 22:30 排程：若 21:00 因資料未更新失敗，再試一次（仍失敗就發警報）
  python -X utf8 tg_dplan_bot.py --remind        # 08:00 排程：今天的 D-Plan 還沒產生就提醒
憑證：專案根目錄 .env 的 TELEGRAM_TOKEN_ESUN（建議專用 bot；沒設則用 TELEGRAM_TOKEN）、TELEGRAM_CHAT_ID。
只處理 TELEGRAM_CHAT_ID 傳來的訊息；其他人傳的一律忽略。
指令：傳資料包 JSON 檔＝產生 D-Plan；/status＝最近一次結果；/help。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

B = Path(__file__).resolve().parent
ROOT = B.parent
OPS = Path(os.environ.get("ESUN_OPS_DIR") or ROOT / "ops")
TAG = os.environ.get("ESUN_TAG", "AI CUP")
LOG = OPS / "bot.log"
PY = sys.executable


def env():
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")                                    # 專案根目錄 .env（跨平台）
        legacy = Path(os.environ.get("ESUN_TG_ENV", ""))               # 選用：沿用其他專案的 .env
        if legacy.is_file():
            load_dotenv(legacy)
    except Exception:
        pass
    tok = os.getenv("TELEGRAM_TOKEN_ESUN") or os.getenv("TELEGRAM_TOKEN")
    chat = os.getenv("TELEGRAM_CHAT_ID")
    if not tok or not chat:
        sys.exit("缺 TELEGRAM_TOKEN_ESUN／TELEGRAM_TOKEN 或 TELEGRAM_CHAT_ID")
    return tok, str(chat)


def log(msg):
    OPS.mkdir(exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


def api(tok, method, **kw):
    """審查附錄：發送類 API 重試 3 次（getUpdates 長輪詢不重試，由 loop 自己重連）。"""
    tries = 1 if method == "getUpdates" else 3
    for k in range(tries):
        try:
            if "files" in kw:                          # 檔案串流讀過就空了 → 每次重開
                for v in kw["files"].values():
                    v[1].seek(0)
            return requests.post(f"https://api.telegram.org/bot{tok}/{method}", timeout=60, **kw).json()
        except Exception:  # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def send(tok, chat, text):
    api(tok, "sendMessage", json={"chat_id": chat, "text": f"[{TAG}] " + text})


def send_file(tok, chat, path, caption):
    with open(path, "rb") as f:
        r = api(tok, "sendDocument", data={"chat_id": chat, "caption": f"[{TAG}] " + caption[:1000]},
                files={"document": (Path(path).name, f)})
    if not r.get("ok"):
        log(f"sendDocument failed {r}")
        send(tok, chat, f"❌ D-Plan 檔案傳送失敗（{r.get('description')}），檔案在電腦：{path}")
    return bool(r.get("ok"))


def handle_datapack(tok, chat, file_id, name):
    info = api(tok, "getFile", json={"file_id": file_id})
    raw = requests.get(f"https://api.telegram.org/file/bot{tok}/{info['result']['file_path']}", timeout=60).content
    try:
        dp = json.loads(raw.decode("utf-8-sig"))
        assert dp.get("doc_type") == "DataPack"
    except Exception:
        send(tok, chat, f"❌ {name} 不是官方資料包（doc_type≠DataPack）")
        return
    if dp.get("account") is None or {"prev_settlement", "prev_close"} & set(dp.get("missing") or []):   # 審查 #5
        send(tok, chat, f"⏳ 資料包 {dp.get('trade_date')} 的前一日結算還沒產生，請晚點重新下載再傳")
        return
    (OPS / "datapack").mkdir(parents=True, exist_ok=True)
    p = OPS / "datapack" / f"{dp['trade_date']}.json"
    p.write_bytes(raw)
    if 15 <= datetime.now().hour < 21:              # 1027：下午收到一律先存，等 21:00 排程（FinLab 全部資料表更新完）再產
        log(f"datapack stored, defer to 21:00: {p}")
        send(tok, chat, f"🗂 已存檔 {dp['trade_date']} 資料包。等 21:00 排程（FinLab 資料更新完）再用這份官方資料包產生 D-Plan，不用再傳。")
        return
    send(tok, chat, f"📥 收到 {dp['trade_date']} 資料包（{dp['team_id']}），開始產生 D-Plan，約 3–8 分鐘…")
    log(f"run live_run {p}")
    r = subprocess.run([PY, "-X", "utf8", str(B / "live_run.py"), "--datapack", str(p)], cwd=B,
                       capture_output=True, text=True, encoding="utf-8", timeout=1800)
    log(f"exit {r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}")
    if "DATA_NOT_READY" in (r.stderr or "") + (r.stdout or ""):
        send(tok, chat, f"🗂 已存檔 {dp['trade_date']} 資料包。FinLab 今天收盤還沒更新，21:00 排程會自動改用這份官方資料包產生 D-Plan（不用再傳）。")
        return
    if send_result(tok, chat, dp["trade_date"], r):
        (OPS / "dplan" / f"{dp['trade_date']}_official_sent").write_text(datetime.now().isoformat(), encoding="utf-8")


def pending_datapack(today: str) -> Path | None:
    """交易日 > today（早上補跑含 today）、已收到但還沒產出官方版 D-Plan 的資料包。"""
    early = datetime.now().hour < 15
    for f in sorted((OPS / "datapack").glob("*.json"), reverse=True):
        T = f.stem
        if (T > today or (early and T == today)) and not (OPS / "dplan" / f"{T}_official_sent").exists():
            return f
    return None

def send_result(tok, chat, trade_date, r):
    sf = OPS / "dplan" / f"{trade_date}_summary.json"
    if not sf.exists():
        send(tok, chat, f"❌ 產生失敗（exit {r.returncode}），請看 ops/bot.log：\n{(r.stderr or '')[-800:]}")
        return False
    s = json.loads(sf.read_text(encoding="utf-8"))
    head = (f"第 {s['day_no']} 日 {s['trade_date']}｜{'重算目標' if s['rebalance'] else '維護日'}\n"
            f"委託 {s['n_orders']} 筆（買 {s['buys']}／賣 {s['sells']}）｜委託後 {s['n_hold_after']} 檔｜現金 {s['cash_after']:.1%}\n"
            f"Active Share 最低 {s['active_share_min']:.1%}（{s['as_etf']}）｜版本 {s['code_version']}")
    if s["notes"]:
        head += "\n" + "\n".join(s["notes"])
    if s["errors"]:
        send(tok, chat, "🚫 驗證未通過，不要上傳：\n" + head + "\n" + "\n".join(s["errors"][:10]))
        return False
    return send_file(tok, chat, s["file"], "📎 這個 JSON 檔就是當日 D-Plan，直接上傳後台（不要開啟修改）\n✅ " + head +
                     "\n\n上傳後務必按「送出繳交」，再到「每日數據→當日委託」核對委託張數。")


def _sent_after(today: str, kind: str) -> bool:
    """交易日 > today 的 D-Plan 是否已以 kind（auto_sent／official_sent）送出。"""
    early = datetime.now().hour < 15                    # 交易日早上補跑：T == today 也算
    return any(f.name.split("_")[0] > today or (early and f.name.split("_")[0] == today)
               for f in (OPS / "dplan").glob(f"*_{kind}"))


def auto(final: bool):
    """自動模式：不等資料包，用自記帳推進並產生下一個交易日的 D-Plan。"""
    tok, chat = env()
    now = datetime.now()
    log(f"auto run final={final}")
    today = now.strftime("%Y-%m-%d")
    # 審查 #1：官方資料包版已送出 → 不再用自記帳覆寫；22:30 若 21:00 已送出 → 不重跑（避免磁碟版與已送版不同）
    if _sent_after(today, "official_sent"):
        log("official D-Plan already sent for next trade day; skip auto")
        return
    if final and _sent_after(today, "auto_sent"):
        log("21:00 already sent; skip final")
        return
    dpf = pending_datapack(today)                # 下午先傳的官方資料包 → 晚上以官方版產製
    args = ["--datapack", str(dpf)] if dpf else []
    r = subprocess.run([PY, "-X", "utf8", str(B / "live_run.py"), *args], cwd=B, capture_output=True, text=True,
                       encoding="utf-8", timeout=2400)
    log(f"auto exit {r.returncode}\n{r.stdout[-1500:]}\n{r.stderr[-2500:]}")
    if "DATA_NOT_READY" in (r.stderr or "") + (r.stdout or ""):
        if final:
            send(tok, chat, "🚨 22:30 FinLab 今天的收盤資料仍未更新，自動模式無法產生 D-Plan。"
                            "請改用：後台下載資料包傳給我（資料仍不全時我會再提醒），或明早 07:30 前再跑一次 --auto。")
        else:
            log("data not ready; will retry at 22:30")
        return
    try:
        out = json.loads(r.stdout.strip().splitlines()[-1])
        trade_date = out["trade_date"]
    except Exception:
        send(tok, chat, f"❌ 自動模式失敗（exit {r.returncode}），請看 ops/bot.log：\n{(r.stderr or '')[-800:]}")
        return
    if final and list((OPS / "dplan").glob(f"D-Plan_*_{trade_date}.json")) and (OPS / "dplan" / f"{trade_date}_auto_sent").exists():
        return                                   # 21:00 已成功送出，22:30 不重送
    if send_result(tok, chat, trade_date, r):
        kind = "official_sent" if dpf else "auto_sent"
        (OPS / "dplan" / f"{trade_date}_{kind}").write_text(now.isoformat(), encoding="utf-8")


def loop():
    tok, chat = env()
    off = 0
    log("bot start")
    for i in range(30):                    # 11/08：開機登入時網路未通 → 這行丟例外、bot 靜默結束
        try:
            send(tok, chat, "🤖 D-Plan bot 上線。傳官方資料包 JSON 給我即可。")
            break
        except Exception as e:  # noqa: BLE001
            log(f"startup send error {e!r}")
            time.sleep(20)
    while True:
        try:
            u = api(tok, "getUpdates", json={"offset": off, "timeout": 50})
            for x in u.get("result", []):
                off = x["update_id"] + 1
                msg = x.get("message") or {}
                if str(msg.get("chat", {}).get("id")) != chat:
                    continue
                doc, text = msg.get("document"), (msg.get("text") or "").strip()
                if doc and doc.get("file_name", "").lower().endswith(".json"):
                    handle_datapack(tok, chat, doc["file_id"], doc["file_name"])
                elif text.startswith("/status"):
                    fs = sorted((OPS / "dplan").glob("*_summary.json"))
                    send(tok, chat, fs[-1].read_text(encoding="utf-8")[:3500] if fs else "還沒有任何結果")
                elif text.startswith("/help") or text:
                    send(tok, chat, "傳官方資料包（文件繳交頁「下載資料包」的 JSON）給我，我會回傳當日 D-Plan。/status 看最近一次結果。")
        except Exception as e:  # noqa: BLE001
            log(f"loop error {e!r}")
            time.sleep(10)


def remind():
    tok, chat = env()
    today = datetime.now().strftime("%Y-%m-%d")
    if datetime.now().weekday() >= 5:
        return
    if not list((OPS / "dplan").glob(f"D-Plan_*_{today}.json")):
        send(tok, chat, f"⏰ {today} 的 D-Plan 還沒產生！08:55 截止：請下載資料包傳給我。\n"
                        "📮 若是競賽網站壞掉無法上傳：08:55 前把 D-Plan .json 寄 intelligent-finance@esunbank.com，"
                        "說明原因並附錯誤截圖。每隊每日限一封；無正當理由累計 2 次會取消資格。")


if __name__ == "__main__":
    if "--remind" in sys.argv:
        remind()
    elif "--auto" in sys.argv:
        auto("--final" in sys.argv)
    else:
        loop()
