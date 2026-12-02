@echo off
REM Double-click to open the web front end in your browser.
REM First run sets up Python packages (a few minutes).
cd /d "%~dp0"
if not exist .venv (
    echo Setting up for the first time...
    python -m venv .venv
    call .venv\Scripts\activate
    pip install -r requirements.txt
) else (
    call .venv\Scripts\activate
    pip install -q streamlit==1.66.1
)
streamlit run app.py
pause
