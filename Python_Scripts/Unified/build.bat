@echo off
echo ============================================
echo  SuperEllen CPI — Build Standalone .exe
echo ============================================
echo.

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Install Python 3.10-3.12.
    pause
    exit /b 1
)

:: Install dependencies
echo Installing dependencies...
pip install -r requirements.txt
pip install pyinstaller

:: Build
echo.
echo Building executable...
pyinstaller superellen.spec --noconfirm

echo.
if exist dist\superellen\superellen.exe (
    echo [SUCCESS] Built: dist\superellen\superellen.exe
    echo.
    echo Usage:
    echo   dist\superellen\superellen.exe inspect --browse
    echo   dist\superellen\superellen.exe match --browse --xlsx
    echo   dist\superellen\superellen.exe analyze --browse
    echo   dist\superellen\superellen.exe gui --mock
) else (
    echo [ERROR] Build failed. Check output above.
)
pause
