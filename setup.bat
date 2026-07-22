@echo off
echo ============================================
echo   SmartGuard - Setup Script (Windows)
echo ============================================
echo.

echo [1/5] Creating virtual environment...
python -m venv venv
call venv\Scripts\activate

echo [2/5] Upgrading pip...
python -m pip install --upgrade pip

echo [3/5] Installing dependencies...
pip install -r requirements.txt

echo [4/5] Downloading spaCy model...
python -m spacy download en_core_web_sm

echo [5/5] Setup complete!
echo.
echo ============================================
echo   To run the project:
echo   1. Activate venv:  venv\Scripts\activate
echo   2. Run eval:       python eval.py --sweep
echo   3. Run dashboard:  streamlit run app.py
echo ============================================
pause
