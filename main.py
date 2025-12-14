#!/usr/bin/env python3
"""
量化因子分析回测平台 - 主入口
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def main():
    """主函数"""
    print("=== 量化因子分析回测平台 ===")
    print("1. 启动Web界面")
    print("2. 启动CLI界面")
    print("3. 运行因子分析")
    print("4. 运行回测")
    
    choice = input("请选择模式 (1-4): ").strip()
    
    if choice == "1":
        from ui.web_app import run_web_app
        run_web_app()
    elif choice == "2":
        from ui.cli_interface import run_cli
        run_cli()
    elif choice == "3":
        from factor_analysis.analyzer import run_factor_analysis
        run_factor_analysis()
    elif choice == "4":
        from backtest.engine import run_backtest
        run_backtest()
    else:
        print("无效选择")

if __name__ == "__main__":
    main()