@echo off
chcp 65001 >nul
title Extrator de Folhas de Ponto (Python + OCR) - Porta 3000
cd /d "%~dp0"
if not exist ".venv\Scripts\streamlit.exe" (
    echo [ERRO] Ambiente virtual .venv nao encontrado em %~dp0
    pause
    exit /b 1
)
echo ===============================================================
echo   Iniciando Extrator de Folhas de Ponto em Python (Streamlit)
echo   Acesse no navegador: http://localhost:3000/
echo ===============================================================
start "" "http://localhost:3000/"
".venv\Scripts\streamlit.exe" run app.py --server.port 3000 --server.headless true
pause
