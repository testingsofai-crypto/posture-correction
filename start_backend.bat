@echo off
echo ============================================
echo  PostureAI - Starting Python Backend...
echo ============================================
cd /d "%~dp0backend"

:: Create venv if it doesn't exist
if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
)

:: Activate venv
call venv\Scripts\activate.bat

:: Install dependencies
echo Installing Python dependencies...
pip install -r requirements.txt

:: Start the server
echo.
echo Starting backend server on http://localhost:5000
python app.py
pause
