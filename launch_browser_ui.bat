@echo off
setlocal

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo.
    echo Could not find the project virtual environment at .venv\Scripts\python.exe
    echo Open cmd here and run:
    echo   py -3.10 -m venv .venv
    echo   .venv\Scripts\activate.bat
    echo   pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

echo Starting Indian Sign Language browser UI...
echo Close this window or press Ctrl+C to stop the app.
echo.

".venv\Scripts\python.exe" web_app.py
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo The browser UI stopped with exit code %EXIT_CODE%.
    pause
)

endlocal
