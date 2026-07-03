@REM 完整重訓，刷新資料
@echo off
setlocal
cd /d "%~dp0"
".\.venv\Scripts\python.exe" "daily_transformer_only.py" --mode train --refresh-data

pause
