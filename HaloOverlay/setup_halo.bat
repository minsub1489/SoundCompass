@echo off
setlocal
set "SCRIPT_DIR=%~dp0"

py -3.12 -c "import sys" >nul 2>&1
if not errorlevel 1 (
    set "PY=py -3.12"
) else (
    where python >nul 2>&1
    if errorlevel 1 (
        echo [setup] Python 3.12 is required but was not found.
        echo [setup] Install it from https://www.python.org/downloads/ and run this file again.
        pause
        exit /b 1
    )
    set "PY=python"
)

%PY% "%SCRIPT_DIR%tools\setup_halo.py" %*
if errorlevel 1 (
    echo.
    echo [setup] Setup failed. Read the error above.
    pause
    exit /b 1
)

echo.
echo [setup] Setup complete. Double-click launch_halo.bat to start.
pause
endlocal
