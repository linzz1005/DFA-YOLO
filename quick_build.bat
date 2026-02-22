@echo off
chcp 65001 >nul
echo ============================================================
echo AI Detection Studio - Quick Build Script
echo ============================================================
echo.

echo [1/4] Cleaning previous builds...
if exist "build" rmdir /s /q "build"
if exist "dist" rmdir /s /q "dist"
if exist "*.spec" del /q "*.spec"
echo      ✓ Cleanup completed
echo.

echo [2/4] Building Chinese Version (AI_Detection_Studio_CN.exe)...
pyinstaller --onefile --windowed --name AI_Detection_Studio_CN main.py
if errorlevel 1 (
    echo      ✗ Chinese version build failed
    pause
    exit /b 1
)
echo      ✓ Chinese version built successfully
echo.

echo [3/4] Building English Version (AI_Detection_Studio_EN.exe)...
pyinstaller --onefile --windowed --name AI_Detection_Studio_EN --add-data "languages.json;." main_en.py
if errorlevel 1 (
    echo      ✗ English version build failed
    pause
    exit /b 1
)
echo      ✓ English version built successfully
echo.

echo [4/4] Copying language file...
copy /y languages.json dist\languages.json >nul
echo      ✓ Language file copied
echo.

echo ============================================================
echo Build Summary
echo ============================================================
echo ✓ Chinese Version: dist\AI_Detection_Studio_CN.exe
echo ✓ English Version: dist\AI_Detection_Studio_EN.exe
echo ✓ Language File:   dist\languages.json
echo.
echo All builds completed successfully!
echo Output directory: %CD%\dist
echo ============================================================
echo.

pause
