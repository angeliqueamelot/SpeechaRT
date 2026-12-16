@echo off
setlocal

cd /d "%~dp0.."

if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" -m SpeechaRT
) else (
    where py >nul 2>nul
    if errorlevel 1 (
        python -m SpeechaRT
    ) else (
        py -3 -m SpeechaRT
    )
)

if errorlevel 1 (
    echo.
    echo SpeechaRT n'a pas pu demarrer. Verifiez Python et les dependances.
    pause
    exit /b 1
)
