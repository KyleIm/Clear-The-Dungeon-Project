@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Project .venv is missing. See docs\constrained_shop_rl.md.
    exit /b 1
)
".venv\Scripts\python.exe" -m constrained_rl.runner resume %*
exit /b %ERRORLEVEL%
