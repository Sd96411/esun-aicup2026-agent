@echo off
rem 08:00 reminder: upload deadline 08:55.
cd /d "%~dp0..\backtest"
python -X utf8 tg_dplan_bot.py --remind
