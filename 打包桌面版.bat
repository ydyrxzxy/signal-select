@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PY="
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not defined PY if exist "D:\MenSAD\.venv\Scripts\python.exe" set "PY=D:\MenSAD\.venv\Scripts\python.exe"
if not defined PY set "PY=python"
echo.
echo   newsig 桌面版打包：PyInstaller onedir（中间文件放系统临时目录，不在项目内生成 build\）
echo   请先关闭正在运行的桌面版窗口。
echo.
"%PY%" -m PyInstaller --clean --noconfirm --workpath "%TEMP%\newsig_build" packaging\newsig_workbench.spec
if errorlevel 1 goto fail
"%PY%" packaging\make_release.py
if errorlevel 1 goto fail
echo.
echo  打包完成：dist\newsig交付工作台\newsig交付工作台.exe 与 dist\newsig交付工作台-v*-win64.zip
echo.
pause
exit /b 0
:fail
echo.
echo  打包失败：请确认已安装 PyInstaller 等打包依赖（pip install -e ".[build]"），并已关闭正在运行的桌面版。
echo.
pause
exit /b 1
