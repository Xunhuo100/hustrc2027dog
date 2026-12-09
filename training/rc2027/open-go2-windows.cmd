@echo off
setlocal
cd /d "%~dp0"
"%~dp0.venv-mujoco-windows\Scripts\python.exe" -u "%~dp0view-go2-windows.py" > "%~dp0go2-windows.log" 2> "%~dp0go2-windows-error.log"
if errorlevel 1 (
    echo Go2 viewer failed. Error details:
    type "%~dp0go2-windows-error.log"
    pause
)
