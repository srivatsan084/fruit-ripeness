@echo off
setlocal EnableExtensions

call :check "Python" python --version
call :check "pip" pip --version
call :check "numpy" python -c "import numpy; print('numpy', numpy.__version__)"
call :check "onnxruntime" python -c "import onnxruntime; print('onnxruntime', onnxruntime.__version__)"
call :check "fastapi" python -c "import fastapi; print('fastapi', fastapi.__version__)"

echo.
echo Setup verification complete.
pause
exit /b 0

:check
set "LABEL=%~1"
shift
echo.
echo Checking %LABEL%...
%*
if errorlevel 1 (
    echo [%LABEL%] FAIL
) else (
    echo [%LABEL%] PASS
)
exit /b 0
