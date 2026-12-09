@echo off
setlocal
cd /d "%~dp0"
wsl -d Ubuntu-22.04 -- bash ./check-rc2027.sh
set "RC2027_EXIT=%ERRORLEVEL%"
pause
exit /b %RC2027_EXIT%
