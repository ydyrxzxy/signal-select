@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PY="
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not defined PY if exist "D:\MenSAD\.venv\Scripts\python.exe" set "PY=D:\MenSAD\.venv\Scripts\python.exe"
if not defined PY set "PY=python"
echo.
echo   newsig 交付工作台：启动本机分析服务并打开浏览器
echo   地址：http://127.0.0.1:8765/   （关闭本窗口即停止服务）
echo.
"%PY%" -m newsig serve --open %*
if errorlevel 1 goto fail
goto end
:fail
echo.
echo 启动失败：请确认 Python 依赖已安装，或使用 D:\MenSAD\.venv 环境。
pause
:end
endlocal
