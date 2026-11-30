@echo off
REM ActivitySense - double click this to start the app on Windows

cd /d "%~dp0"

echo.
echo   ActivitySense
echo   ================================
echo.

if not exist ".venv\Scripts\python.exe" goto novenv

call .venv\Scripts\activate.bat
python CHECK_FILES.py
if errorlevel 1 goto failed

echo.
echo   Starting... your browser will open in a moment.
echo   Press Ctrl+C in this window to stop.
echo.

streamlit run app.py
goto end

:novenv
echo   No .venv folder found in this directory.
echo.
echo   Create it once with these three commands:
echo.
echo      python -m venv .venv
echo      .venv\Scripts\activate.bat
echo      pip install -r requirements.txt
echo.
echo   Then double click this file again.
echo.
pause
goto end

:failed
echo.
echo   File check failed. Fix the red lines above.
echo.
pause

:end
