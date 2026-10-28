
@echo off
cd /d "%~dp0"

echo Checking Python 3.12...
py -3.12 --version
if errorlevel 1 (
    echo Python 3.12 is required but was not found.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating MatchIQ virtual environment...
    py -3.12 -m venv .venv
)

call ".venv\Scripts\activate.bat"
if errorlevel 1 (
    echo Failed to activate the virtual environment.
    pause
    exit /b 1
)

python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt

cd /d "%~dp0\backend"
python app.py

pause
