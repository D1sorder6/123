@echo off
chcp 65001 >nul
title 停车场图像处理系统

:start
cls
echo ==========================================
echo   停车场图像处理系统 - 数字图像处理课程项目
echo ==========================================
echo.

:: 检查Python
echo [1/3] 检查Python环境...
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未找到Python，请安装Python 3.8或更高版本
    echo.
    echo 下载地址: https://www.python.org/downloads/
    echo 安装时请勾选 "Add Python to PATH"
    echo.
    pause
    exit /b 1
)
echo [OK] Python已安装
python --version

:: 检查依赖
echo.
echo [2/3] 检查依赖包...
python -c "import cv2, numpy, matplotlib" 2>nul
if errorlevel 1 (
    echo [警告] 缺少依赖包，正在安装...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo [错误] 依赖安装失败，请手动运行: pip install -r requirements.txt
        pause
        exit /b 1
    )
)
echo [OK] 依赖包已安装

:: 生成示例图像（如果需要）
echo.
echo [3/3] 准备示例图像...
if not exist "images\parking_day.jpg" (
    echo 生成示例图像...
    python tests\generate_sample_images.py
)

:: 显示菜单
echo.
echo ==========================================
echo   请选择运行模式:
echo ==========================================
echo   1. 启动图形界面
echo   2. 处理白天场景图像
echo   3. 处理夜间场景图像
echo   4. 处理复杂场景图像
echo   5. 白天/夜间对比分析
echo   6. 运行单元测试
echo   7. 显示帮助信息
echo   0. 退出
echo ==========================================
echo.

set /p choice="请输入选项 (0-7): "

if "%choice%"=="1" goto gui
if "%choice%"=="2" goto day
if "%choice%"=="3" goto night
if "%choice%"=="4" goto complex
if "%choice%"=="5" goto compare
if "%choice%"=="6" goto test
if "%choice%"=="7" goto help
if "%choice%"=="0" goto end

echo.
echo [错误] 无效选项，请重新选择
pause
goto start

:gui
echo.
echo 正在启动图形界面...
cd src && python main.py --gui
if errorlevel 1 (
    echo.
    echo [错误] 程序运行失败，请查看上方错误信息
    pause
)
cd ..
goto end

:day
echo.
echo 正在处理白天场景图像...
cd src && python main.py -i ..\images\parking_day.jpg -ap
if errorlevel 1 (
    echo.
    echo [错误] 处理失败，请查看上方错误信息
    pause
)
cd ..
goto end

:night
echo.
echo 正在处理夜间场景图像...
cd src && python main.py -i ..\images\parking_night.jpg -ap
if errorlevel 1 (
    echo.
    echo [错误] 处理失败，请查看上方错误信息
    pause
)
cd ..
goto end

:complex
echo.
echo 正在处理复杂场景图像...
cd src && python main.py -i ..\images\parking_complex.jpg -ap
if errorlevel 1 (
    echo.
    echo [错误] 处理失败，请查看上方错误信息
    pause
)
cd ..
goto end

:compare
echo.
echo 正在进行白天/夜间对比分析...
cd src && python main.py -d
if errorlevel 1 (
    echo.
    echo [错误] 分析失败，请查看上方错误信息
    pause
)
cd ..
goto end

:test
echo.
echo 正在运行单元测试...
python tests\test_system.py
if errorlevel 1 (
    echo.
    echo [错误] 测试失败，请查看上方错误信息
    pause
)
goto end

:help
echo.
echo ==========================================
echo   使用说明:
echo ==========================================
echo.
echo   图形界面模式:
echo     python main.py --gui
echo.
echo   命令行模式 - 处理图像:
echo     python main.py -i [图像路径]
echo.
echo   命令行模式 - 处理视频:
echo     python main.py -v [视频路径]
echo.
echo   全部功能:
echo     python main.py -i [图像路径] -m all
echo.
echo   自动参数调节:
echo     python main.py -i [图像路径] -ap
echo.
pause
goto start

:end
echo.
echo ==========================================
echo   程序已退出
echo ==========================================
echo.
pause
exit /b 0
