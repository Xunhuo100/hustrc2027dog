@echo off
setlocal
call "%~dp0open-dog-gym-viewer.cmd" --watch %*
exit /b %ERRORLEVEL%
