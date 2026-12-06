@echo off
setlocal
title BiteLens - Insect Bite Pattern Recognition ML App
pushd "%~dp0" || exit /b 1
set "APP_URL=http://localhost/IPT_ABANCIO/"
set "HEALTH_URL=http://127.0.0.1:5000/api/health"
curl.exe --noproxy "*" --fail --silent --max-time 5 --output NUL "%APP_URL%"
if errorlevel 1 (
    echo Could not reach %APP_URL%
    echo Start Apache in the XAMPP Control Panel, then run this launcher again.
    popd
    pause
    exit /b 1
)

curl.exe --noproxy "*" --fail --silent --max-time 3 --output NUL "%HEALTH_URL%"
if not errorlevel 1 goto check_camera
if not "%errorlevel%"=="7" goto camera_unavailable
if not exist ".venv\Scripts\python.exe" goto camera_unavailable

echo Starting the BiteLens live camera service...
powershell.exe -NoProfile -Command "Start-Process -FilePath '.\.venv\Scripts\python.exe' -ArgumentList 'app.py' -WindowStyle Hidden -RedirectStandardOutput '.\.venv\camera-service.out.log' -RedirectStandardError '.\.venv\camera-service.log' -ErrorAction Stop"
if errorlevel 1 goto camera_unavailable

:check_camera
curl.exe --noproxy "*" --fail --silent --max-time 3 --retry 30 --retry-connrefused --retry-delay 1 --retry-max-time 40 "%HEALTH_URL%" | findstr /L /C:"\"camera_ready\":true" >NUL
if not errorlevel 1 goto open_scanner

:camera_unavailable
echo The live camera service is unavailable. You can still scan a photo.
if exist ".venv\camera-service.log" echo See .venv\camera-service.log for startup details.

:open_scanner
echo Opening %APP_URL%
start "" "%APP_URL%"
set "LAUNCH_RESULT=%ERRORLEVEL%"
popd
exit /b %LAUNCH_RESULT%
