@echo off
setlocal
py -3.10 -m venv .venv
if errorlevel 1 goto failed
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
if errorlevel 1 goto failed
pip install -r requirements.txt
if errorlevel 1 goto failed
echo.
echo Setup complete. Run run_dashboard.bat to start the app.
pause
exit /b 0
:failed
echo Setup failed. Install Python 3.10 or 3.11 and try again.
pause
exit /b 1
