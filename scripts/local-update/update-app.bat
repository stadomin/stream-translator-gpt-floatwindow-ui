@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0update-app.ps1" %*
pause
