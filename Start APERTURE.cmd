@echo off
setlocal
set "aperture_python=%~dp0.venv\Scripts\python.exe"
if not exist "%aperture_python%" (
    echo APERTURE's Python environment is missing. See docs\INSTALLATION.md.
    pause
    exit /b 1
)
"%aperture_python%" -B "%~dp0app\launch_web.py" %*
set "aperture_exit=%errorlevel%"
if not "%aperture_exit%"=="0" pause
exit /b %aperture_exit%
