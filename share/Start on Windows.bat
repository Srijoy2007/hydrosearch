@echo off
title HydroSearch - keep this window open
cd /d "%~dp0"
if not exist "pyproject.toml" goto notextracted
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul
if errorlevel 1 (
  echo First start: installing uv, the tool that sets everything up...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
)
where uv >nul 2>nul
if errorlevel 1 goto failed
echo Starting. The first time can take several minutes...
uv run --frozen python -m hydrosearch.live.browser
if errorlevel 1 goto failed
goto end
:notextracted
echo Please extract the ZIP first: right-click it and choose "Extract All".
goto end
:failed
echo.
echo It could not start. Check the internet connection and try again.
echo If it still fails, send a photo of this window.
:end
pause
