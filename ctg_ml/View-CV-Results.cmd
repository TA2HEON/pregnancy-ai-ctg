@echo off
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Train-CV-Live.ps1" -ViewOnly
pause
