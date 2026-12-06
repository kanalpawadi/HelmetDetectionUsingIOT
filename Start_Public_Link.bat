@echo off
title Helmet Detection - Public Link
cd /d "%~dp0"

echo ==================================================
echo   Helmet Detection - free public link (Cloudflare)
echo ==================================================
echo.
echo 1. Start_Helmet_Detection.bat must already be running.
echo 2. Look below for a line like:
echo        https://something-random.trycloudflare.com
echo    Share that link. Anyone can watch the dashboard;
echo    only this laptop's network can switch the relay.
echo 3. Close this window to stop sharing.
echo.

where cloudflared >nul 2>nul || (
    echo [error] cloudflared is not installed. Install it with:
    echo         winget install Cloudflare.cloudflared
    goto :end
)

cloudflared tunnel --no-autoupdate --url http://localhost:8000

:end
echo.
pause
