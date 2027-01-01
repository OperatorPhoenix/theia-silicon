@echo off
setlocal
set "SILICON_DIR=%~dp0"
if "%SILICON_DIR:~-1%"=="\" set "SILICON_DIR=%SILICON_DIR:~0,-1%"
for %%I in ("%SILICON_DIR%\..") do set "RELEASES_DIR=%%~fI"

set "CORE_SRC=%RELEASES_DIR%\theia\src"
set "SILICON_SRC=%SILICON_DIR%\src"

if exist "%CORE_SRC%" (
    if defined PYTHONPATH (
        set "PYTHONPATH=%CORE_SRC%;%SILICON_SRC%;%PYTHONPATH%"
    ) else (
        set "PYTHONPATH=%CORE_SRC%;%SILICON_SRC%"
    )
) else (
    if defined PYTHONPATH (
        set "PYTHONPATH=%SILICON_SRC%;%PYTHONPATH%"
    ) else (
        set "PYTHONPATH=%SILICON_SRC%"
    )
)

echo Launching THEIA Studio with the Digital Silicon spoke...
python3 -B -X utf8 -m theia_dynamics.cli studio %*
endlocal
