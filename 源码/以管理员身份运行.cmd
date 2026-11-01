@echo off
set "SNAKE110_EXE=%~dp0SnakeAssistant110.exe"
powershell.exe -NoProfile -Command "try { Start-Process -FilePath $env:SNAKE110_EXE -WorkingDirectory ([System.IO.Path]::GetDirectoryName($env:SNAKE110_EXE)) -Verb RunAs -ErrorAction Stop } catch { Write-Host $_.Exception.Message; Read-Host 'Press Enter' }"
