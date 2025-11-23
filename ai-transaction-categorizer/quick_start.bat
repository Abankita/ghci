@echo off
REM Quick start script for AI Transaction Categorizer (Windows) - Simplified

echo 🏦 AI Transaction Categorizer - Quick Start
echo ==========================================

REM Check Python version
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python is required but not found
    echo Please install Python 3.8 or higher
    pause
    exit /b 1
)
echo ✅ Python found

REM Install essential dependencies
echo 📥 Installing essential dependencies...
pip install scikit-learn pandas numpy

REM Create directories
echo 📁 Creating directories...
mkdir data\raw data\processed 2>nul

REM Check F1 score with sample data
echo 🎯 Checking F1 score with sample data...
python check_f1.py --create-sample

echo.
echo 🎉 Setup completed successfully!
echo.
echo ✅ Your F1 score results are shown above
echo.
echo Next steps:
echo 1. To check F1 with your own data:
echo    python check_f1.py --data your_data.csv
echo.
echo 2. Optional: Install API dependencies for web service:
echo    pip install fastapi uvicorn streamlit

pause