@echo off
echo Creating virtual environment with Python 3.10...
py -3.10 -m venv venv

echo Activating environment and installing dependencies...
call venv\Scripts\activate.bat
pip install -r requirements.txt

echo.
echo ✅ Environment setup complete.
echo To activate it later, run: venv\Scripts\activate.bat
pause