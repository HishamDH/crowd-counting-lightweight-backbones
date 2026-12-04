@echo off
rem Runs a script of this folder with the GPU Python environment; output goes to logs\<first argument>.
rem Usage: py.cmd <log name> <script.py> [args...]
setlocal
set HF_HOME=%~dp0..\_env\hf_cache
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set PYTHONUNBUFFERED=1
set LOG=%~dp0..\logs\%1
cd /d "%~dp0"
shift
"<project>\_env\venv\Scripts\python.exe" %1 %2 %3 %4 %5 %6 %7 %8 %9 > "%LOG%" 2>&1
echo exit %errorlevel% >> "%LOG%"
