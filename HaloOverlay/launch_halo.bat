@echo off
setlocal
set SCRIPT_DIR=%~dp0
if exist "%SCRIPT_DIR%analyzer\.venv\Scripts\python.exe" (
    set PY=%SCRIPT_DIR%analyzer\.venv\Scripts\python.exe
) else (
    set PY=py -3.12
)
%PY% "%SCRIPT_DIR%tools\launcher.py" %*
endlocal
