@echo off
setlocal EnableExtensions EnableDelayedExpansion

set "PYTHON_SCRIPTS=C:\Users\nsriv\AppData\Roaming\Python\Python314\Scripts"

echo Checking PATH...

for /f "tokens=2,*" %%A in ('reg query "HKCU\Environment" /v Path 2^>nul') do (
    if /i "%%A"=="REG_EXPAND_SZ" set "USER_PATH=%%B"
    if /i "%%A"=="REG_SZ" set "USER_PATH=%%B"
)

if not defined USER_PATH set "USER_PATH="

echo ;%USER_PATH%; | find /i ";%PYTHON_SCRIPTS%;" >nul
if not errorlevel 1 (
    echo Python 3.14 Scripts already in PATH. Nothing to do.
    echo.
    echo Current user PATH:
    echo %USER_PATH%
    pause
    exit /b 0
)

if "%USER_PATH%"=="" (
    set "NEW_PATH=%PYTHON_SCRIPTS%"
) else (
    set "NEW_PATH=%USER_PATH%;%PYTHON_SCRIPTS%"
)

call :strlen NEW_PATH_LENGTH NEW_PATH
if %NEW_PATH_LENGTH% GTR 1024 (
    echo WARNING: User PATH would be %NEW_PATH_LENGTH% characters.
    echo setx can truncate PATH values longer than 1024 characters.
    echo Nothing was changed. Please add this path manually:
    echo %PYTHON_SCRIPTS%
    pause
    exit /b 1
)

echo Adding Python 3.14 Scripts to PATH...
setx PATH "%NEW_PATH%" >nul
if errorlevel 1 (
    echo Failed to update PATH.
    pause
    exit /b 1
)

echo Done. Please close and reopen your terminal for changes to take effect.
echo.
echo Final user PATH:
echo %NEW_PATH%
pause
exit /b 0

:strlen
setlocal EnableDelayedExpansion
set "string=!%~2!"
set "length=0"
:strlen_loop
if defined string (
    set "string=!string:~1!"
    set /a length+=1
    goto strlen_loop
)
endlocal & set "%~1=%length%"
exit /b 0
