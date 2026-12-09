@echo off
setlocal
cd /d "%~dp0"
rem Workaround for WSLg #1456 / OpenVMM #4274:
rem After Ubuntu-22.04 auto-terminates on idle, the first Weston startup in the
rem same WSL2 VM can hit EIO on /mnt/shared_memory and fall back to COPY MODE
rem (use_gfxredir = 0), making Windows show a transparent window. Restarting
rem Weston once inside the WSLg system distro restores use_gfxredir = 1 without
rem shutting down WSL.
wsl.exe -d Ubuntu-22.04 -- bash -c "for i in 1 2 3 4 5 6 7 8 9 10; do grep -q 'use_gfxredir =' /mnt/wslg/weston.log 2>/dev/null && break; sleep 0.2; done; grep 'use_gfxredir =' /mnt/wslg/weston.log 2>/dev/null | tail -n 1 | grep -q '= 0'"
if "%ERRORLEVEL%"=="0" (
    echo [WSLg] Detected COPY MODE ^(use_gfxredir = 0^), restarting Weston to restore display...
    wsl.exe -d Ubuntu-22.04 --system -u root -- pkill -x weston >nul 2>&1
)
wsl.exe -d Ubuntu-22.04 -- bash open-dog-gym-viewer.sh %*
set "VIEWER_EXIT=%ERRORLEVEL%"
if not "%VIEWER_EXIT%"=="0" pause
exit /b %VIEWER_EXIT%
