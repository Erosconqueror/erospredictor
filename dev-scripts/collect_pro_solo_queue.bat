@echo off
setlocal
pushd "%~dp0.."
"env\Scripts\python.exe" -m caedrel_ai.solo_queue %*
set "soloExit=%ERRORLEVEL%"
popd
pause
exit /b %soloExit%
