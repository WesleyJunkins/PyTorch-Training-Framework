@echo off
REM PyTorch Training Framework Setup Script for Windows
REM This script sets up the virtual environment, installs dependencies, and creates necessary directories

echo ==========================================
echo PyTorch Training Framework Setup
echo ==========================================
echo.

REM Get the current working directory (where the user is running the script from)
REM The user should be in the PyTorch Training Framework directory
set "PROJECT_DIR=%CD%"

echo Project directory: %PROJECT_DIR%
echo.

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH.
    echo Please install Python 3.7 or higher and add it to your PATH.
    pause
    exit /b 1
)

for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PYTHON_VERSION=%%i
echo Found Python: %PYTHON_VERSION%
echo.

REM Create virtual environment if it doesn't exist
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
    echo [OK] Virtual environment created
) else (
    echo [OK] Virtual environment already exists
)

echo.

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat
echo [OK] Virtual environment activated
echo.

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip --quiet
echo [OK] pip upgraded
echo.

REM Install requirements
echo Installing dependencies from requirements.txt...
if exist "requirements.txt" (
    pip install -r requirements.txt
    echo [OK] Dependencies installed from project requirements.txt
) else if exist "setup\requirements.txt" (
    pip install -r setup\requirements.txt
    echo [OK] Dependencies installed from setup\requirements.txt
) else (
    echo Warning: requirements.txt not found. Installing default packages...
    pip install numpy matplotlib torch pandas
    echo [OK] Default dependencies installed
)
echo.

REM Create necessary directories
echo Creating project directories...
if not exist "configs" mkdir configs
if not exist "generations" mkdir generations
if not exist "logs" mkdir logs
if not exist "models" mkdir models
echo [OK] Directories created: configs, generations, logs, models
echo.

REM Summary
echo ==========================================
echo Setup Complete!
echo ==========================================
echo.
echo Virtual environment: %PROJECT_DIR%\venv
echo Directories created: configs, generations, logs, models
echo.
echo To activate the virtual environment in the future, run:
echo   venv\Scripts\activate
echo.
echo To deactivate, run:
echo   deactivate
echo.
echo You can now start using the framework!
echo Example: python run_train.py example_configs\config_example.json
echo.
pause

