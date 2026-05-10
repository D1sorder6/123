@echo off
chcp 65001 >nul
title 停车场图像处理系统
echo ==========================================
echo   停车场图像处理系统 - 数字图像处理课程项目
echo ==========================================
echo.

:: 检查Python
python --version >nul 2>&1
if errorlevel 1 (
    echo 错误: 未找到Python，请安装Python 3.8或更高版本
    pause
    exit /b 1
)

:: 检查依赖
echo 检查依赖...
python -c "import cv2" 2>nul
if errorlevel 1 (
    echo 正在安装依赖...
    pip install -r requirements.txt
)

:: 生成示例图像
echo.
echo 生成示例图像...
python tests\generate_sample_images.py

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

set /p choice=请输入选项 (0-7): 

cd src

if "%choice%"=="1" goto gui
if "%choice%"=="2" goto day
if "%choice%"=="3" goto night
if "%choice%"=="4" goto complex
if "%choice%"=="5" goto compare
if "%choice%"=="6" goto test
if "%choice%"=="7" goto help
if "%choice%"=="0" goto end

echo 无效选项
goto end

:gui
echo 启动图形界面...
python main.py --gui
goto end

:day
echo 处理白天场景图像...
python main.py -i ..\images\parking_day.jpg -ap
goto end

:night
echo 处理夜间场景图像...
python main.py -i ..\images\parking_night.jpg -ap
goto end

:complex
echo 处理复杂场景图像...
python main.py -i ..\images\parking_complex.jpg -ap
goto end

:compare
echo 白天/夜间对比分析...
python main.py -d
goto end

:test
echo 运行单元测试...
cd ..
python tests\test_system.py
goto end

:help
echo.
echo 使用说明:
echo   图形界面: python main.py --gui
echo   处理图像: python main.py -i [图像路径]
echo   处理视频: python main.py -v [视频路径]
echo   全部功能: python main.py -i [图像路径] -m all
echo   自动参数: python main.py -i [图像路径] -ap
echo.
pause
goto end

:end
cd ..
echo.
echo 程序已退出
pause
