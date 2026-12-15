@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "EXE=%~dp0dist\newsig交付工作台\newsig交付工作台.exe"
if not exist "%EXE%" (
  echo.
  echo 未找到桌面版程序：%EXE%
  echo 请先双击项目根目录的 打包桌面版.bat 生成，或改用 启动交付工作台.bat（浏览器模式）。
  echo.
  pause
  exit /b 1
)
start "" "%EXE%"
endlocal
