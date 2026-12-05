@echo off
title BiteLens - Insect Bite Pattern Recognition ML App
echo Starting BiteLens ML Web Application...
echo Open http://127.0.0.1:5000 in your browser.
start "" http://127.0.0.1:5000
"%~dp0.venv\Scripts\python.exe" "%~dp0app.py"
pause
