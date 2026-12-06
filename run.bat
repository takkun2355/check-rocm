@echo off
setlocal
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" %*
if errorlevel 1 (
    echo.
    echo check-rocm ended with an error.
    pause
)
exit /b %ERRORLEVEL%
