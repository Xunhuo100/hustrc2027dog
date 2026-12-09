@echo off
setlocal
cd /d "%~dp0"
"%~dp0.venv-mujoco-windows\Scripts\python.exe" "%~dp0tools\rc2027\launch_live_windows.py" %*
set "RC2027_EXIT=%ERRORLEVEL%"
if not "%RC2027_EXIT%"=="0" pause
exit /b %RC2027_EXIT%
