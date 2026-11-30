@echo off
setlocal
pushd "%~dp0.."
"env\Scripts\python.exe" -m caedrel_ai.download_data --install %*
set "proDataExit=%ERRORLEVEL%"
popd
pause
exit /b %proDataExit%
