@echo off
echo 启动量化因子分析回测平台...
echo.

REM 检查虚拟环境是否存在
if not exist "myenv" (
    echo 错误: 虚拟环境 myenv 不存在
    echo 请先创建虚拟环境并安装依赖包
    pause
    exit /b 1
)

REM 激活虚拟环境
call myenv\Scripts\activate

REM 检查系统是否正常
python test_system.py

if %errorlevel% neq 0 (
    echo.
    echo 系统测试失败，请检查错误信息
    pause
    exit /b 1
)

echo.
echo 系统测试通过！正在启动Web界面...
echo.
echo 访问地址: http://localhost:8501
echo.
echo 按 Ctrl+C 停止服务

REM 启动Streamlit应用
streamlit run ui/app.py

pause