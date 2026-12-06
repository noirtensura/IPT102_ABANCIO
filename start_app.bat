@echo off
setlocal
title BiteLens - Insect Bite Pattern Recognition ML App
set "APP_URL=http://localhost/IPT_ABANCIO/"
curl.exe --noproxy "*" --fail --silent --max-time 5 --output NUL "%APP_URL%"
if errorlevel 1 (
    echo Could not reach %APP_URL%
    echo Start Apache in the XAMPP Control Panel, then run this launcher again.
    pause
    exit /b 1
)
echo Opening %APP_URL%
start "" "%APP_URL%"
