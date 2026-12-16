@echo off
cd /d "%~dp0"
call "%~dp0start.cmd" diamond4 --live --rounds 5
pause
