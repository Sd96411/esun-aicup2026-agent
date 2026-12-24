@echo off
rem Telegram bot: receives the official DataPack, returns the D-Plan. Started at logon.
cd /d "%~dp0..\backtest"
python -X utf8 tg_dplan_bot.py
