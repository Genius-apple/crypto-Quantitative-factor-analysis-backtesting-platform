"""
量化因子分析应用 - 简化版本
使用延迟导入和错误处理解决Streamlit导入问题
"""

import streamlit as st
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any
import logging
import os
import json
from datetime import datetime, timedelta
from pathlib import Path
import plotly.graph_objects as go
import sys

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

logger = logging.getLogger(__name__)

# 延迟导入函数
def import_module(module_name, class_name):
    """延迟导入模块中的类"""
    try:
        module = __import__(module_name, fromlist=[class_name])
        return getattr(module, class_name)
    except ImportError as e:
        logger.warning(f"导入 {module_name}.{class_name} 失败: {e}")
        return None

# 延迟创建实例的函数
def get_data_loader():
    """获取数据加载器实例"""
    DataLoader = import_module('data_processing.loader', 'DataLoader')
    return DataLoader() if DataLoader else None

def get_factor_factory():
    """获取因子工厂实例"""
    FactorFactory = import_module('factor_building.base', 'FactorFactory')
    return FactorFactory() if FactorFactory else None

def get_factor_evaluator():
    """获取因子评估器实例"""
    FactorEvaluator = import_module('factor_analysis.evaluator', 'FactorEvaluator')
    return FactorEvaluator() if FactorEvaluator else None

def get_backtest_engine():
    """获取回测引擎实例"""
    BacktestEngine = import_module('backtesting.engine', 'BacktestEngine')
    return BacktestEngine() if BacktestEngine else None

def get_report_generator():
    """获取报告生成器实例"""
    ReportGenerator = import_module('reporting.generator', 'ReportGenerator')
    return ReportGenerator() if ReportGenerator else None

def get_factor_library_manager():
    """获取因子库管理器实例"""
    FactorLibraryManager = import_module('factor_library.manager', 'FactorLibraryManager')
    return FactorLibraryManager() if FactorLibraryManager else None

def get_factor_scoring_system():
    """获取因子评分系统实例"""
    FactorScoringSystem = import_module('factor_library.scoring', 'FactorScoringSystem')
    return FactorScoringSystem() if FactorScoringSystem else None

def get_factor_ranking_system():
    """获取因子排名系统实例"""
    FactorRankingSystem = import_module('factor_library.ranking', 'FactorRankingSystem')
    return FactorRankingSystem() if FactorRankingSystem else None

def get_project_manager():
    """获取项目管理器实例"""
    ProjectManager = import_module('ui.project_manager', 'ProjectManager')
    return ProjectManager() if ProjectManager else None

def get_user_action_logger():
    """获取用户操作日志实例"""
    UserActionLogger = import_module('ui.logger', 'UserActionLogger')
    return UserActionLogger() if UserActionLogger else None

def get_settings():
    """获取配置设置"""
    try:
        from config import settings
        return settings
    except ImportError:
        return None

class QuantFactorApp:
    """量化因子分析应用"""
    
    def __init__(self):
        self.settings = get_settings()
        self.project_manager = get_project_manager()
        self.action_logger = get_user_action_logger()
        
        # 初始化会话状态
        if 'loaded_data' not in st.session_state:
            st.session_state.loaded_data = {}
        if 'current_project' not in st.session_state:
            st.session_state.current_project = None
        if 'evaluation_results' not in st.session_state:
            st.session_state.evaluation_results = {}
        if 'backtest_results' not in st.session_state:
            st.session_state.backtest_results = {}
    
    def run(self):
        """运行应用"""
        st.set_page_config(
            page_title="量化因子分析平台",
            page_icon="📊",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        st.title("📊 量化因子分析回测平台")
        st.markdown("---")
        
        # 检查系统状态
        if not self._check_system_status():
            return
        
        # 渲染侧边栏
        self._render_sidebar()
        
        # 渲染主内容
        self._render_main_content()
    
    def _check_system_status(self):
        """检查系统状态"""
        if not self.settings:
            st.error("❌ 系统配置加载失败，请检查config.py文件")
            return False
        
        # 检查数据目录
        data_dir = Path("data")
        if not data_dir.exists():
            st.warning("⚠️ 数据目录不存在，请确保data/目录存在并包含数据文件")
        
        return True
    
    def _render_sidebar(self):
        """渲染侧边栏"""
        with st.sidebar:
            st.header("🚀 导航菜单")
            
            # 项目选择
            st.subheader("📁 项目管理")
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("新建项目", key="new_project_btn"):
                    self._create_new_project()
            
            with col2:
                if st.button("加载项目", key="load_project_btn"):
                    self._load_project()
            
            # 功能模块
            st.subheader("🔧 功能模块")
            
            selected_module = st.radio(
                "选择功能模块:",
                ["数据管理", "因子构建", "因子评估", "因子库", "回测系统", "报告生成", "系统设置"]
            )
            
            # 根据选择显示相应内容
            st.session_state.selected_module = selected_module
    
    def _render_main_content(self):
        """渲染主内容"""
        selected_module = st.session_state.get('selected_module', '数据管理')
        
        if selected_module == "数据管理":
            self._show_data_management()
        elif selected_module == "因子构建":
            self._show_factor_building()
        elif selected_module == "因子评估":
            self._show_factor_evaluation()
        elif selected_module == "因子库":
            self._show_factor_library()
        elif selected_module == "回测系统":
            self._show_backtesting()
        elif selected_module == "报告生成":
            self._show_report_generation()
        elif selected_module == "系统设置":
            self._show_system_settings()
    
    def _create_new_project(self):
        """创建新项目"""
        st.info("创建新项目功能")
    
    def _load_project(self):
        """加载项目"""
        st.info("加载项目功能")
    
    def _show_data_management(self):
        """显示数据管理界面"""
        st.header("📊 数据管理")
        
        # 检查数据目录
        data_dir = Path("data")
        if not data_dir.exists():
            st.error("数据目录不存在")
            return
        
        data_files = list(data_dir.glob("*.feather"))
        if not data_files:
            st.warning("数据目录中没有找到.feather文件")
            return
        
        st.success(f"找到 {len(data_files)} 个数据文件")
        
        # 显示文件列表
        selected_file = st.selectbox("选择数据文件", [f.name for f in data_files])
        
        if st.button("加载数据", key="load_data_btn"):
            try:
                # 尝试加载数据
                data_loader = get_data_loader()
                if data_loader:
                    data = data_loader.load_feather_data(str(data_dir / selected_file))
                    st.session_state.loaded_data[selected_file] = data
                    st.success(f"数据加载成功！共 {len(data)} 条记录")
                else:
                    st.error("数据加载器不可用")
            except Exception as e:
                st.error(f"数据加载失败: {e}")
    
    def _show_factor_building(self):
        """显示因子构建界面"""
        st.header("🔧 因子构建")
        st.info("因子构建功能")
    
    def _show_factor_evaluation(self):
        """显示因子评估界面"""
        st.header("📈 因子评估")
        st.info("因子评估功能")
    
    def _show_factor_library(self):
        """显示因子库界面"""
        st.header("📚 因子库")
        st.info("因子库管理功能")
    
    def _show_backtesting(self):
        """显示回测界面"""
        st.header("⚡ 回测系统")
        st.info("回测系统功能")
    
    def _show_report_generation(self):
        """显示报告生成界面"""
        st.header("📋 报告生成")
        st.info("报告生成功能")
    
    def _show_system_settings(self):
        """显示系统设置界面"""
        st.header("⚙️ 系统设置")
        
        st.subheader("系统信息")
        st.write(f"数据目录: {self.settings.DATA_DIR if self.settings else 'N/A'}")
        st.write(f"支持的时间周期: {self.settings.SUPPORTED_TIMEFRAMES if self.settings else 'N/A'}")
        st.write(f"支持的币种: {self.settings.SUPPORTED_SYMBOLS if self.settings else 'N/A'}")
        
        st.subheader("模块状态")
        modules = [
            ("数据加载器", get_data_loader()),
            ("因子工厂", get_factor_factory()),
            ("因子评估器", get_factor_evaluator()),
            ("回测引擎", get_backtest_engine()),
            ("报告生成器", get_report_generator()),
            ("因子库管理器", get_factor_library_manager()),
            ("因子评分系统", get_factor_scoring_system()),
            ("因子排名系统", get_factor_ranking_system()),
            ("项目管理器", get_project_manager()),
            ("操作日志", get_user_action_logger())
        ]
        
        for name, instance in modules:
            status = "✅ 正常" if instance else "❌ 不可用"
            st.write(f"{name}: {status}")

def main():
    """主函数"""
    app = QuantFactorApp()
    app.run()

if __name__ == "__main__":
    main()