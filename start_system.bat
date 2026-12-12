@echo off
echo =======================================================
echo Starting ClinFusion AI Multimodal Pipeline
echo =======================================================

echo.
echo [1/2] Starting ClinFusion Simple Backend on Port 8000 (Using GPU 1)...
set PYTHONPATH=D:\ClinFusionAI
set CUDA_VISIBLE_DEVICES=1
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
start cmd /k "cd /d D:\ClinFusionAI && .\venv\Scripts\python.exe src\api\simple_server.py"

echo.
echo [2/2] Starting React Vite Frontend on Port 5173...
start cmd /k "cd /d D:\ClinFusionAI\frontend && npm run dev"

echo.
echo Both servers are starting in separate windows!
echo Please open your browser and navigate to: http://localhost:5173/
echo =======================================================
pause
