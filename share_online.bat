@echo off
title Lumina3D — Live Public HTTPS Share (Port 8082)
echo ============================================================
echo   Starting Lumina3D local server + Cloudflare HTTPS Tunnel
echo   Keep this window open while sharing your public link!
echo ============================================================
start "Lumina3D Server" cmd /k "cd /d %~dp0 && python server.py --port 8082"
timeout /t 2 /nobreak >nul
"C:\Users\namkh\.gemini\antigravity\scratch\bin\cloudflared.exe" tunnel --url http://127.0.0.1:8082 --no-autoupdate
