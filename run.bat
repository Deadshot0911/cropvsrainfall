@echo off
echo =====================================
echo   Crop Yield ML System Setup
echo =====================================

:: Step 1: Check Python
python --version >nul 2>&1
IF %ERRORLEVEL% NEQ 0 (
    echo ❌ Python not found! Please install Python first.
    pause
    exit
)

echo ✅ Python found

:: Step 2: Install dependencies
echo Installing required libraries...
pip install --upgrade pip
pip install flask numpy scikit-learn joblib pandas

echo ✅ Dependencies installed

:: Step 3: Train Model
echo Training ML models...
python train_model.py

IF %ERRORLEVEL% NEQ 0 (
    echo ❌ Error during training!
    pause
    exit
)

echo ✅ Model training complete

:: Step 4: Run Flask App
echo Starting server...
echo Open browser at: http://127.0.0.1:5000

python app.py

pause