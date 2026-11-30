@echo off
setlocal
set "aperture_pythonw=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%aperture_pythonw%" (
    echo APERTURE's Python environment is missing.
    echo Expected file: "%aperture_pythonw%"
    pause
    exit /b 1
)
start "" "%aperture_pythonw%" -B "%~dp0app\memory_panel.py" %*
