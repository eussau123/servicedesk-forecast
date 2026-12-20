@echo off
cd /d "%~dp0"
set "UV=%USERPROFILE%\.local\bin\uv.exe"
if not exist ".venv\Scripts\python.exe" "%UV%" venv --python 3.13
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -c "import streamlit, statsmodels, plotly, sklearn, openpyxl" 2>nul
if errorlevel 1 "%UV%" pip install --python ".venv\Scripts\python.exe" -r requirements.txt
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 goto fail
exit /b 0
:fail
echo.
echo ERROR. Make a screenshot of this window.
pause
