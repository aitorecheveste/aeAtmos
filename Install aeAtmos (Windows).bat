@echo off
setlocal
rem PowerShell 7 exports its own PSModulePath; Windows PowerShell 5.1 then cannot autoload its modules.
set "PSModulePath="
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0installer\bootstrap.ps1" %*
set "rc=%errorlevel%"
if "%rc%"=="0" exit /b 0
echo.%* | find /i "--yes" >nul
if errorlevel 1 pause
exit /b %rc%