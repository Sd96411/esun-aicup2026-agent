@echo off
rem Register Windows Task Scheduler jobs (Sun-Fri: Sunday night produces Monday's plan).
set OPS=%~dp0
schtasks /Create /F /TN "esun_aicup_bot" /SC ONLOGON /TR "\"%OPS%run_bot.cmd\""
schtasks /Create /F /TN "esun_aicup_auto" /SC WEEKLY /D SUN,MON,TUE,WED,THU,FRI /ST 21:00 /TR "\"%OPS%run_auto.cmd\""
schtasks /Create /F /TN "esun_aicup_auto_final" /SC WEEKLY /D SUN,MON,TUE,WED,THU,FRI /ST 22:30 /TR "\"%OPS%run_auto.cmd\" --final"
schtasks /Create /F /TN "esun_aicup_remind" /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 08:00 /TR "\"%OPS%run_remind.cmd\""
