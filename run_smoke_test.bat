@echo off
setlocal
set "ROOT=%~dp0"
set "PY="
if exist "%ROOT%.venv\Scripts\python.exe" (
  set "PY=%ROOT%.venv\Scripts\python.exe"
) else (
  where python >nul 2>nul
  if not errorlevel 1 (
    set "PY=python"
  ) else (
    where python3 >nul 2>nul
    if not errorlevel 1 (
      set "PY=python3"
    )
  )
)
if "%PY%"=="" (
  echo Error: Python 3.11+ not found. Please create .venv or add python to PATH.
  exit /b 1
)
set "PYTHONIOENCODING=utf-8"
"%PY%" "%ROOT%scripts\production\worker_daemon.py" --smoke-test --out-dir "%ROOT%outputs\smoke_test" %*
exit /b %ERRORLEVEL%
