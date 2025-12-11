@echo off
chcp 65001 >nul
echo ========================================
echo باز کردن PowerShell در پوشه پروژه...
echo ========================================
echo.
powershell -NoExit -Command "cd '%~dp0'; Write-Host 'PowerShell باز شد!' -ForegroundColor Green; Write-Host ''; Write-Host 'برای اجرای برنامه:' -ForegroundColor Yellow; Write-Host 'python example_book.py' -ForegroundColor Cyan; Write-Host 'python tsetRag.py' -ForegroundColor Cyan; Write-Host ''"





