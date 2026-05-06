@echo off
echo ============================================
echo  PostureAI - Starting Node.js Frontend...
echo ============================================
cd /d "%~dp0frontend"

:: Install npm packages if needed
if not exist node_modules (
    echo Installing Node.js dependencies...
    npm install
)

echo.
echo Starting frontend server on http://localhost:3000
echo Open your browser at http://localhost:3000
npm start
pause
