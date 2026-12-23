@echo off
cd /d "%~dp0"
set "PATH=%CD%\.tools\git\cmd;%PATH%"
set "PIP_CACHE_DIR=%CD%\.cache\pip"
set "TEMP=%CD%\.cache\tmp"
set "TMP=%TEMP%"
if not exist "%TEMP%" mkdir "%TEMP%"
call ".venv\Scripts\activate.bat"
python --version
python -m pip --version
git --version
if /i "%~1" neq "check" cmd /k
