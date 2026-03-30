@echo off
REM ═══════════════════════════════════════════════════════════════════════
REM  SuperEllen CPI Acquisition System — Build Script (Windows)
REM ═══════════════════════════════════════════════════════════════════════
REM
REM  This script builds the application into a standalone .exe package.
REM
REM  Prerequisites:
REM    1. Python 3.10+ (with pip)
REM    2. All project dependencies installed
REM    3. (Optional) Opal Kelly FrontPanel SDK for hardware support
REM    4. (Optional) UPX for binary compression (reduces size ~30%%)
REM
REM  Usage:
REM    build.bat              — full build (clean + build + package)
REM    build.bat --quick      — build only (skip clean and venv setup)
REM    build.bat --clean      — clean build artifacts only
REM
REM  Output:
REM    dist\SuperEllenCPI\    — complete application directory
REM    dist\SuperEllenCPI\SuperEllenCPI.exe  — main executable
REM ═══════════════════════════════════════════════════════════════════════

setlocal enabledelayedexpansion

set APP_NAME=SuperEllenCPI
set SCRIPT_DIR=%~dp0
set BUILD_DIR=%SCRIPT_DIR%build
set DIST_DIR=%SCRIPT_DIR%dist
set VENV_DIR=%SCRIPT_DIR%.build_venv

echo.
echo  ╔═══════════════════════════════════════════════════╗
echo  ║  SuperEllen CPI — Build System                   ║
echo  ║  QuOT Lab, Universita degli Studi di Bari        ║
echo  ╚═══════════════════════════════════════════════════╝
echo.

REM ── Handle --clean flag ──
if "%1"=="--clean" (
    echo [CLEAN] Removing build artifacts...
    if exist "%BUILD_DIR%" rmdir /s /q "%BUILD_DIR%"
    if exist "%DIST_DIR%" rmdir /s /q "%DIST_DIR%"
    if exist "%VENV_DIR%" rmdir /s /q "%VENV_DIR%"
    echo [CLEAN] Done.
    goto :EOF
)

REM ── Check Python ──
echo [CHECK] Python installation...
python --version 2>nul
if errorlevel 1 (
    echo [ERROR] Python not found. Install Python 3.10+ and add to PATH.
    goto :ERROR
)

REM ── Setup virtual environment (skip with --quick) ──
if "%1"=="--quick" goto :SKIP_VENV

if not exist "%VENV_DIR%\Scripts\activate.bat" (
    echo [SETUP] Creating build virtual environment...
    python -m venv "%VENV_DIR%"
)

echo [SETUP] Activating virtual environment...
call "%VENV_DIR%\Scripts\activate.bat"

echo [SETUP] Installing dependencies...
pip install --upgrade pip >nul 2>&1
pip install -r "%SCRIPT_DIR%requirements.txt" >nul 2>&1
pip install pyinstaller >nul 2>&1

REM Check if UPX is available (optional, for compression)
where upx >nul 2>&1
if errorlevel 1 (
    echo [INFO] UPX not found — binaries will not be compressed.
    echo        Install UPX from https://upx.github.io/ for ~30%% size reduction.
) else (
    echo [INFO] UPX found — binaries will be compressed.
)

:SKIP_VENV

REM ── Clean previous build ──
echo [BUILD] Cleaning previous build...
if exist "%BUILD_DIR%" rmdir /s /q "%BUILD_DIR%"
if exist "%DIST_DIR%\%APP_NAME%" rmdir /s /q "%DIST_DIR%\%APP_NAME%"

REM ── Run PyInstaller ──
echo [BUILD] Running PyInstaller...
echo.

pyinstaller "%SCRIPT_DIR%superellen_cpi.spec" ^
    --distpath "%DIST_DIR%" ^
    --workpath "%BUILD_DIR%" ^
    --noconfirm

if errorlevel 1 (
    echo.
    echo [ERROR] PyInstaller build failed. See output above for details.
    goto :ERROR
)

echo.
echo [BUILD] PyInstaller completed successfully.

REM ── Post-build: add support files ──
echo [PACK] Adding support files...

REM Create config directory
if not exist "%DIST_DIR%\%APP_NAME%\config" mkdir "%DIST_DIR%\%APP_NAME%\config"

REM Generate default configuration
python -c "from config import SystemConfig; SystemConfig().save('%DIST_DIR%/%APP_NAME%/config/default_config.yaml')" 2>nul

REM Copy README
(
echo ═══════════════════════════════════════════════════════════════
echo  SuperEllen CPI Acquisition System
echo  QuOT Laboratory, Universita degli Studi di Bari Aldo Moro
echo  NQSTI PE0000023 — Spoke 4
echo ═══════════════════════════════════════════════════════════════
echo.
echo QUICK START:
echo   1. Double-click SuperEllenCPI.exe
echo   2. The application starts in MOCK MODE ^(simulated data^)
echo.
echo HARDWARE MODE:
echo   1. Install the Opal Kelly FrontPanel SDK
echo   2. Copy okFrontPanel.dll to this directory
echo   3. Connect the SuperAlice board^(s^) via USB
echo   4. Run: SuperEllenCPI.exe --hardware
echo.
echo OFFLINE ANALYSIS:
echo   SuperEllenCPI.exe --offline --dir-a path\to\sensor1 --dir-b path\to\sensor2
echo.
echo CONFIGURATION:
echo   Edit config\default_config.yaml to change default parameters.
echo   Or create a custom config and load with: --config my_config.yaml
echo.
echo COMMAND LINE OPTIONS:
echo   --mock          Use simulated data ^(default^)
echo   --hardware      Use real FPGA hardware
echo   --board-a SN    Serial number of Sensor 1 board
echo   --board-b SN    Serial number of Sensor 2 board
echo   --bitfile PATH  FPGA bitfile path
echo   --config PATH   Configuration YAML file
echo   --offline       Offline processing mode
echo   --dir-a PATH    Sensor 1 data directory ^(offline mode^)
echo   --dir-b PATH    Sensor 2 data directory ^(offline mode^)
echo.
echo TROUBLESHOOTING:
echo   - "Opal Kelly SDK not found": Install FrontPanel SDK or copy
echo     okFrontPanel.dll to this directory
echo   - Application crashes on start: Run from command prompt to see errors:
echo       cd path\to\SuperEllenCPI
echo       SuperEllenCPI.exe --mock
echo   - For support, contact the QuOT Lab development team
echo.
) > "%DIST_DIR%\%APP_NAME%\README.txt"

REM ── Report ──
echo.
echo  ╔═══════════════════════════════════════════════════╗
echo  ║  BUILD COMPLETE                                  ║
echo  ╚═══════════════════════════════════════════════════╝
echo.
echo  Output directory: %DIST_DIR%\%APP_NAME%\
echo  Executable:       %DIST_DIR%\%APP_NAME%\%APP_NAME%.exe
echo.

REM Calculate size
set size=0
for /f "tokens=3" %%a in ('dir "%DIST_DIR%\%APP_NAME%" /s /-c ^| findstr "File(s)"') do set size=%%a
echo  Total size:       !size! bytes
echo.

REM ── Check for Opal Kelly SDK ──
if not exist "%DIST_DIR%\%APP_NAME%\okFrontPanel.dll" (
    echo  [NOTE] Opal Kelly SDK not bundled — MOCK MODE only.
    echo         To enable hardware support, copy okFrontPanel.dll
    echo         and _ok.pyd to the output directory.
    echo.
)

echo  To test: %DIST_DIR%\%APP_NAME%\%APP_NAME%.exe --mock
echo.
goto :EOF

:ERROR
echo.
echo  Build failed. Fix the errors above and try again.
exit /b 1
