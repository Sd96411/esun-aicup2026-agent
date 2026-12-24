@echo off
rem Nightly D-Plan run (pass --final for the 22:30 retry; skipped if already sent).
cd /d "%~dp0..\backtest"
python -X utf8 tg_dplan_bot.py --auto %1
