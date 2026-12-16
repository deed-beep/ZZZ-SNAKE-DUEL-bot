@echo off
cd /d "%~dp0"
call "%~dp0start.cmd" context --live --rounds 1
pause
