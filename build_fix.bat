@echo off
setlocal
REM 打包脚本：所有路径基于本脚本所在目录，便于在任意位置检出后直接构建。
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

set "SP=%ROOT%\venv\Lib\site-packages\winpty"
set "PY=%ROOT%\venv\Scripts\python.exe"
set "LOGDIR=%ROOT%\temp"

if not exist "%LOGDIR%" mkdir "%LOGDIR%"

"%PY%" -m PyInstaller --noconfirm --clean --onedir --windowed --name GomokuAssist --paths "%ROOT%\app" --distpath "%ROOT%\dist" --workpath "%ROOT%\build" --specpath "%ROOT%\build" --log-level WARN --hidden-import winpty --hidden-import winpty.ptyprocess --hidden-import winpty.enums --hidden-import windows_capture --hidden-import selftest --hidden-import test_live --hidden-import pynput --hidden-import pynput.keyboard._win32 --hidden-import pynput.mouse._win32 --hidden-import pynput._util --hidden-import pynput._util.win32 --exclude-module tkinter --exclude-module matplotlib --exclude-module pandas --exclude-module scipy --exclude-module IPython --exclude-module PyQt5.QtWebEngineWidgets --add-binary "%SP%\conpty.dll;winpty" --add-binary "%SP%\winpty.dll;winpty" --add-binary "%SP%\winpty-agent.exe;winpty" --add-binary "%SP%\OpenConsole.exe;winpty" "%ROOT%\app\launcher.py" > "%LOGDIR%\build2.log" 2>&1
echo EXITCODE=%ERRORLEVEL%>> "%LOGDIR%\build2.log"
if exist "%ROOT%\dist\GomokuAssist\GomokuAssist.exe" if exist "%ROOT%\engine" xcopy /E /I /Y /Q "%ROOT%\engine" "%ROOT%\dist\GomokuAssist\engine" >> "%LOGDIR%\build2.log" 2>&1
echo DONE>> "%LOGDIR%\build2.log"
