@REM 增量微調，刷新資料
@echo off
setlocal
cd /d "%~dp0"
".\.venv\Scripts\python.exe" "daily_transformer_only.py" --mode update --refresh-data

pause
