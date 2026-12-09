@echo off
setlocal
set OPENBLAS_NUM_THREADS=1
cd /d "%~dp0"
"%~dp0.venv-mujoco-windows\Scripts\python.exe" -u "%~dp0view-go2-policy-windows.py" --robot go2w > "%~dp0go2w-policy-demo.log" 2> "%~dp0go2w-policy-demo-error.log"
if errorlevel 1 (
    type "%~dp0go2w-policy-demo-error.log"
    pause
)
