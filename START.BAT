@echo off
title CardioHybrid 13 - FastAPI & Bilingual WebUI (v2.0)
cd /d "%~dp0"

echo [1/3] Activating Python virtual environment...
if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
)

echo [2/3] Launching browser after 3s startup delay...
start /b cmd /c "timeout /t 3 /nobreak >nul && start "" "http://127.0.0.1:18013/ui/""

echo [3/3] Starting CardioHybrid 13 FastAPI service (http://127.0.0.1:18013/ui/)...
uvicorn code.service.app:APP --host 127.0.0.1 --port 18013

pause
