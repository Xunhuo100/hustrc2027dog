@echo off
setlocal
cd /d "%~dp0"
wsl -d Ubuntu-22.04 -- bash ./run-rc2027.sh --headless %*
set "RC2027_EXIT=%ERRORLEVEL%"
if not "%RC2027_EXIT%"=="0" pause
exit /b %RC2027_EXIT%
