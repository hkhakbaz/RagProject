@echo off
REM باز کردن Windows Terminal در پوشه پروژه

REM بررسی وجود Windows Terminal
where wt >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo باز کردن Windows Terminal...
    wt -d "%~dp0"
) else (
    echo Windows Terminal پیدا نشد!
    echo.
    echo لطفاً Windows Terminal را از Microsoft Store نصب کنید:
    echo https://aka.ms/terminal
    echo.
    echo یا از PowerShell استفاده کنید:
    start powershell -NoExit -Command "cd '%~dp0'"
    pause
)





