@echo off
REM Double-click to start the P3 ECG demo; it opens in your browser at http://localhost:8501
cd /d "%~dp0..\.."
".venv\Scripts\python.exe" -m streamlit run code\demo\app.py
