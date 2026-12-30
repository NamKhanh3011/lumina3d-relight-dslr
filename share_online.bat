@echo off
title Lumina3D — Live Permanent Cloudflare VPC Connection (Port 8082)
echo ========================================================================
echo   Permanent Live URL : https://lumina3d.namkhanh3011.workers.dev
echo   Local Server       : http://127.0.0.1:8082
echo   Keep this window open for full OpenCV 4K UHD acceleration!
echo ========================================================================
start "Lumina3D Server" cmd /k "cd /d %~dp0 && python server.py --port 8082"
timeout /t 2 /nobreak >nul
"C:\Users\namkh\.gemini\antigravity\scratch\bin\cloudflared.exe" tunnel --no-autoupdate run --protocol quic --token-file "C:\Users\namkh\.gemini\antigravity\scratch\bin\.cf_tunnel_token"
