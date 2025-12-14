"""
量化因子分析应用 - 基于Streamlit的交互式界面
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
import os
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# 直接导入模块中的类，而不是导入实例
try:
    from data_processing.loader import DataLoader
    from factor_building.base import FactorFactory
    from factor_analysis.evaluator import FactorEvaluator
    from backtesting.engine import BacktestEngine
    from reporting.generator import ReportGenerator
    from factor_library.manager import FactorLibraryManager
    from factor_library.scoring import FactorScoringSystem
    from factor_library.ranking import FactorRankingSystem
    from config import settings
    
    # 创建实例
    data_loader = DataLoader()
    factor_factory = FactorFactory()
    factor_evaluator = FactorEvaluator()
    backtest_engine = BacktestEngine()
    report_generator = ReportGenerator()
    factor_library_manager = FactorLibraryManager()
    factor_scoring_system = FactorScoringSystem()
    factor_ranking_system = FactorRankingSystem()
    
except ImportError as e:
    print(f"导入错误: {e}")
    # 创建空实例以避免运行时错误
    data_loader = None
    factor_factory = None
    factor_evaluator = None
    backtest_engine = None
    report_generator = None
    factor_library_manager = None
    factor_scoring_system = None
    factor_ranking_system = None
    from config import settings

# 导入当前目录的模块
try:
    from project_manager import ProjectManager
    from logger import UserActionLogger
except ImportError:
    # 如果绝对导入失败，尝试相对导入
    try:
        from .project_manager import ProjectManager
        from .logger import UserActionLogger
    except ImportError:
        # 创建空类以避免运行时错误
        class ProjectManager:
            def __init__(self):
                pass
        class UserActionLogger:
            def __init__(self):
                pass

logger = logging.getLogger(__name__)

class QuantFactorApp:
    """量化因子分析应用"""
    
    def __init__(self):
        self.project_manager = ProjectManager()
        self.action_logger = UserActionLogger()
        
        # 初始化会话状态
        self._init_session_state()
    
    def _init_session_state(self):
        """初始化Streamlit会话状态"""
        if 'current_project' not in st.session_state:
            st.session_state.current_project = None
        
        if 'loaded_data' not in st.session_state:
            st.session_state.loaded_data = {}
        
        if 'factors_created' not in st.session_state:
            st.session_state.factors_created = {}
        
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
        
        # 应用标题
        st.title("📊 量化因子分析平台")
        st.markdown("---")
        
        # 侧边栏导航
        self._render_sidebar()
        
        # 主内容区域
        self._render_main_content()
    
    def _render_sidebar(self):
        """渲染侧边栏"""
        with st.sidebar:
            st.header("导航菜单")
            
            # 项目管理
            st.subheader("📁 项目管理")
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("新建项目", key="new_project_btn"):
                    self._create_new_project()
            
            with col2:
                if st.button("加载项目", key="load_project_btn"):
                    self._load_project()
            
            # 数据管理
            st.subheader("📊 数据管理")
            if st.button("加载数据", key="load_data_sidebar_btn"):
                self._load_data_interface()
            
            # 因子分析
            st.subheader("🔍 因子分析")
            analysis_options = [
                "因子构建", "因子评估", "因子库管理", 
                "回测分析", "报告生成"
            ]
            
            selected_analysis = st.selectbox(
                "选择分析功能",
                analysis_options
            )
            
            # 更新当前页面
            st.session_state.current_page = selected_analysis
            
            # 系统信息
            st.markdown("---")
            st.subheader("ℹ️ 系统信息")
            
            if st.session_state.current_project:
                st.info(f"当前项目: {st.session_state.current_project}")
            else:
                st.warning("未加载项目")
            
            # 操作日志
            if st.button("查看操作日志", key="view_logs_btn"):
                self._show_action_log()
    
    def _render_main_content(self):
        """渲染主内容区域"""
        current_page = st.session_state.get('current_page', '因子构建')
        
        if current_page == "因子构建":
            self._render_factor_building()
        elif current_page == "因子评估":
            self._render_factor_evaluation()
        elif current_page == "因子库管理":
            self._render_factor_library()
        elif current_page == "回测分析":
            self._render_backtesting()
        elif current_page == "报告生成":
            self._render_report_generation()
    
    def _create_new_project(self):
        """创建新项目"""
        with st.form("new_project_form"):
            project_name = st.text_input("项目名称")
            project_description = st.text_area("项目描述")
            
            if st.form_submit_button("创建项目"):
                if project_name:
                    success = self.project_manager.create_project(
                        project_name, project_description
                    )
                    
                    if success:
                        st.session_state.current_project = project_name
                        self.action_logger.log_action(
                            "create_project", 
                            f"创建项目: {project_name}"
                        )
                        st.success(f"项目 '{project_name}' 创建成功！")
                    else:
                        st.error("项目创建失败")
    
    def _load_project(self):
        """加载项目"""
        available_projects = self.project_manager.list_projects()
        
        if not available_projects:
            st.warning("没有可用的项目")
            return
        
        selected_project = st.selectbox(
            "选择项目",
            available_projects
        )
        
        if st.button("加载项目", key="load_project_main_btn"):
            success = self.project_manager.load_project(selected_project)
            
            if success:
                st.session_state.current_project = selected_project
                
                # 加载项目数据
                project_data = self.project_manager.get_project_data(selected_project)
                self._load_project_data(project_data)
                
                self.action_logger.log_action(
                    "load_project", 
                    f"加载项目: {selected_project}"
                )
                st.success(f"项目 '{selected_project}' 加载成功！")
            else:
                st.error("项目加载失败")
    
    def _load_project_data(self, project_data: Dict):
        """加载项目数据到会话状态"""
        if 'loaded_data' in project_data:
            st.session_state.loaded_data = project_data['loaded_data']
        
        if 'factors_created' in project_data:
            st.session_state.factors_created = project_data['factors_created']
        
        if 'evaluation_results' in project_data:
            st.session_state.evaluation_results = project_data['evaluation_results']
        
        if 'backtest_results' in project_data:
            st.session_state.backtest_results = project_data['backtest_results']
    
    def _load_data_interface(self):
        """数据加载界面"""
        st.subheader("📊 数据加载")
        
        # 数据源选择
        data_source = st.radio(
            "选择数据源",
            ["本地文件", "示例数据"]
        )
        
        if data_source == "本地文件":
            self._load_local_data()
        else:
            self._load_sample_data()
    
    def _load_local_data(self):
        """加载本地数据"""
        st.info("请确保数据文件位于 data/ 目录下")
        
        # 获取可用数据文件
        data_files = self._get_available_data_files()
        
        if not data_files:
            st.warning("data/ 目录下没有找到数据文件")
            return
        
        selected_file = st.selectbox("选择数据文件", data_files)
        
        if st.button("加载数据", key="load_data_main_btn"):
            try:
                # 加载数据
                data = data_loader.load_feather_data(selected_file)
                
                # 保存到会话状态
                symbol = selected_file.replace('.feather', '')
                st.session_state.loaded_data[symbol] = data
                
                self.action_logger.log_action(
                    "load_data", 
                    f"加载数据: {selected_file}"
                )
                
                st.success(f"数据加载成功！共 {len(data)} 条记录")
                
                # 显示数据预览
                st.subheader("数据预览")
                st.dataframe(data.head())
                
            except Exception as e:
                st.error(f"数据加载失败: {e}")
    
    def _load_sample_data(self):
        """加载示例数据"""
        st.info("加载内置的示例加密货币数据")
        
        if st.button("加载示例数据", key="load_sample_data_btn"):
            try:
                # 加载BTC示例数据
                data_files = self._get_available_data_files()
                if data_files:
                    sample_file = data_files[0]  # 使用第一个可用文件
                    data = data_loader.load_feather_data(sample_file)
                    
                    symbol = sample_file.replace('.feather', '')
                    st.session_state.loaded_data[symbol] = data
                    
                    self.action_logger.log_action("load_sample_data", "加载示例数据")
                    st.success(f"示例数据加载成功！符号: {symbol}")
                    
                    # 显示数据预览
                    st.subheader("数据预览")
                    st.dataframe(data.head())
                else:
                    st.warning("没有找到示例数据文件")
                    
            except Exception as e:
                st.error(f"示例数据加载失败: {e}")
    
    def _get_available_data_files(self) -> List[str]:
        """获取可用数据文件列表"""
        data_dir = Path("data")
        if data_dir.exists():
            return [f.name for f in data_dir.glob("*.feather")]
        return []
    
    def _render_factor_building(self):
        """渲染因子构建界面"""
        st.header("🔧 因子构建")
        
        if not st.session_state.loaded_data:
            st.warning("请先加载数据")
            return
        
        # 因子类型选择
        factor_types = factor_factory.get_available_factors()
        selected_factor_type = st.selectbox(
            "选择因子类型",
            list(factor_types.keys())
        )
        
        # 参数配置
        st.subheader("参数配置")
        factor_params = self._render_factor_parameters(selected_factor_type)
        
        # 数据选择
        st.subheader("数据选择")
        selected_symbol = st.selectbox(
            "选择交易对",
            list(st.session_state.loaded_data.keys())
        )
        
        if st.button("构建因子", key="build_factor_btn"):
            self._build_factor(selected_factor_type, factor_params, selected_symbol)
    
    def _render_factor_parameters(self, factor_type: str) -> Dict:
        """渲染因子参数配置"""
        # 根据因子类型显示不同的参数配置
        params = {}
        
        if factor_type == "MA":
            params['window'] = st.slider("移动平均窗口", 5, 100, 20)
        elif factor_type == "RSI":
            params['window'] = st.slider("RSI窗口", 5, 30, 14)
        elif factor_type == "MACD":
            params['fast'] = st.slider("快线周期", 5, 20, 12)
            params['slow'] = st.slider("慢线周期", 15, 50, 26)
            params['signal'] = st.slider("信号线周期", 5, 15, 9)
        
        return params
    
    def _build_factor(self, factor_type: str, params: Dict, symbol: str):
        """构建因子"""
        try:
            data = st.session_state.loaded_data[symbol]
            
            # 创建因子
            factor = factor_factory.create_factor(factor_type, params)
            factor_data = factor.calculate(data)
            
            # 保存因子
            factor_name = f"{factor_type}_{symbol}"
            st.session_state.factors_created[factor_name] = {
                'factor': factor,
                'data': factor_data,
                'symbol': symbol,
                'parameters': params
            }
            
            self.action_logger.log_action(
                "build_factor", 
                f"构建因子: {factor_name}"
            )
            
            st.success(f"因子 '{factor_name}' 构建成功！")
            
            # 显示因子数据预览
            st.subheader("因子数据预览")
            st.dataframe(factor_data.head())
            
            # 显示因子图表
            st.subheader("因子图表")
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=factor_data.index,
                y=factor_data.iloc[:, 0],
                mode='lines',
                name=factor_name
            ))
            st.plotly_chart(fig)
            
        except Exception as e:
            st.error(f"因子构建失败: {e}")
    
    def _render_factor_evaluation(self):
        """渲染因子评估界面"""
        st.header("📈 因子评估")
        
        if not st.session_state.factors_created:
            st.warning("请先构建因子")
            return
        
        # 选择要评估的因子
        factor_names = list(st.session_state.factors_created.keys())
        selected_factors = st.multiselect(
            "选择要评估的因子",
            factor_names
        )
        
        if not selected_factors:
            return
        
        # 评估配置
        st.subheader("评估配置")
        evaluation_method = st.selectbox(
            "评估方法",
            ["IC分析", "收益率分析", "稳定性测试"]
        )
        
        if st.button("执行评估", key="evaluate_factor_btn"):
            self._evaluate_factors(selected_factors, evaluation_method)
    
    def _evaluate_factors(self, factor_names: List[str], method: str):
        """评估因子"""
        try:
            results = {}
            
            for factor_name in factor_names:
                factor_info = st.session_state.factors_created[factor_name]
                factor_data = factor_info['data']
                symbol = factor_info['symbol']
                
                # 获取价格数据
                price_data = st.session_state.loaded_data[symbol]
                
                # 执行评估
                if method == "IC分析":
                    result = factor_evaluator.calculate_ic(factor_data, price_data)
                elif method == "收益率分析":
                    result = factor_evaluator.analyze_factor_returns(factor_data, price_data)
                else:
                    result = factor_evaluator.test_stability(factor_data)
                
                results[factor_name] = result
                
                # 保存评估结果
                st.session_state.evaluation_results[factor_name] = result
            
            self.action_logger.log_action(
                "evaluate_factors", 
                f"评估 {len(factor_names)} 个因子"
            )
            
            st.success("因子评估完成！")
            
            # 显示评估结果
            self._display_evaluation_results(results)
            
        except Exception as e:
            st.error(f"因子评估失败: {e}")
    
    def _display_evaluation_results(self, results: Dict):
        """显示评估结果"""
        st.subheader("评估结果")
        
        # 创建结果表格
        result_data = []
        for factor_name, result in results.items():
            if 'ic_statistics' in result:
                ic_stats = result['ic_statistics']
                result_data.append({
                    '因子名称': factor_name,
                    'IC均值': ic_stats.get('ic_mean', 0),
                    'ICIR': ic_stats.get('ic_ir', 0),
                    'IC正比率': ic_stats.get('ic_positive_ratio', 0)
                })
        
        if result_data:
            df = pd.DataFrame(result_data)
            st.dataframe(df)
    
    def _render_factor_library(self):
        """渲染因子库管理界面"""
        st.header("📚 因子库管理")
        
        # 因子库操作选项
        library_ops = st.radio(
            "选择操作",
            ["浏览因子", "搜索因子", "因子评分", "因子排名"]
        )
        
        if library_ops == "浏览因子":
            self._browse_factors()
        elif library_ops == "搜索因子":
            self._search_factors()
        elif library_ops == "因子评分":
            self._score_factors()
        else:
            self._rank_factors()
    
    def _browse_factors(self):
        """浏览因子"""
        factors = factor_library_manager.list_factors()
        
        if not factors:
            st.info("因子库为空")
            return
        
        st.subheader(f"因子库 ({len(factors)} 个因子)")
        
        for factor in factors:
            with st.expander(f"{factor['name']} (v{factor['version']})"):
                st.write(f"**描述**: {factor.get('description', '无')}")
                st.write(f"**标签**: {', '.join(factor.get('tags', []))}")
                st.write(f"**创建时间**: {factor['created_time']}")
                
                if st.button(f"查看详情", key=f"view_details_{factor['factor_id']}"):
                    self._show_factor_details(factor)
    
    def _search_factors(self):
        """搜索因子"""
        st.subheader("因子搜索")
        
        search_query = st.text_input("搜索关键词")
        search_fields = st.multiselect(
            "搜索字段",
            ["名称", "描述", "标签"],
            default=["名称"]
        )
        
        if st.button("搜索", key="search_factors_btn"):
            if search_query:
                results = factor_library_manager.search_factors(
                    search_query, 
                    [f.lower() for f in search_fields]
                )
                
                st.subheader(f"搜索结果 ({len(results)} 个)")
                
                for factor in results:
                    st.write(f"**{factor['name']}** - {factor.get('description', '')}")
            else:
                st.warning("请输入搜索关键词")
    
    def _score_factors(self):
        """因子评分"""
        st.subheader("因子综合评分")
        
        # 获取需要评分的因子
        factors_to_score = {}
        
        # 从会话状态获取评估结果
        for factor_name, eval_result in st.session_state.evaluation_results.items():
            factors_to_score[factor_name] = eval_result
        
        if not factors_to_score:
            st.warning("请先进行因子评估")
            return
        
        if st.button("执行评分", key="score_factors_btn"):
            scoring_results = factor_scoring_system.score_multiple_factors(factors_to_score)
            
            st.subheader("评分结果")
            st.dataframe(scoring_results)
            
            # 显示评分摘要
            summary = factor_scoring_system.get_scoring_summary(factors_to_score)
            st.subheader("评分摘要")
            st.json(summary)
    
    def _rank_factors(self):
        """因子排名"""
        st.subheader("因子排名")
        
        # 获取需要排名的因子数据
        factors_data = []
        
        for factor_name, eval_result in st.session_state.evaluation_results.items():
            # 这里需要将评估结果转换为排名系统需要的格式
            # 简化实现
            factors_data.append({
                'factor_name': factor_name,
                'comprehensive_score': eval_result.get('overall_score', 0)
            })
        
        if not factors_data:
            st.warning("请先进行因子评估")
            return
        
        ranking_criteria = st.selectbox(
            "排名标准",
            ["综合评分", "预测能力", "稳定性"]
        )
        
        if st.button("执行排名", key="rank_factors_btn"):
            # 执行排名
            ranked_factors = factor_ranking_system.rank_factors(factors_data)
            
            st.subheader("排名结果")
            st.dataframe(ranked_factors)
    
    def _show_factor_details(self, factor: Dict):
        """显示因子详情"""
        st.subheader(f"因子详情: {factor['name']}")
        st.json(factor)
    
    def _render_backtesting(self):
        """渲染回测分析界面"""
        st.header("⚡ 回测分析")
        
        if not st.session_state.factors_created:
            st.warning("请先构建因子")
            return
        
        # 回测配置
        st.subheader("回测配置")
        
        # 选择因子
        factor_names = list(st.session_state.factors_created.keys())
        selected_factors = st.multiselect(
            "选择回测因子",
            factor_names
        )
        
        if not selected_factors:
            return
        
        # 回测参数
        col1, col2 = st.columns(2)
        
        with col1:
            initial_capital = st.number_input("初始资金", value=1000000.0)
            commission = st.number_input("交易手续费", value=0.001)
        
        with col2:
            rebalance_freq = st.selectbox(
                "调仓频率",
                ["每日", "每周", "每月"]
            )
            weighting_scheme = st.selectbox(
                "权重方案",
                ["等权重", "市值加权", "因子加权"]
            )
        
        if st.button("执行回测", key="run_backtest_btn"):
            self._run_backtest(selected_factors, initial_capital, commission, 
                             rebalance_freq, weighting_scheme)
    
    def _run_backtest(self, factor_names: List[str], initial_capital: float,
                     commission: float, rebalance_freq: str, weighting_scheme: str):
        """执行回测"""
        try:
            # 准备回测数据
            factors_data = {}
            price_data = {}
            
            for factor_name in factor_names:
                factor_info = st.session_state.factors_created[factor_name]
                factors_data[factor_name] = factor_info['data']
                
                symbol = factor_info['symbol']
                if symbol not in price_data:
                    price_data[symbol] = st.session_state.loaded_data[symbol]
            
            # 执行回测
            result = backtest_engine.run_backtest(
                factors_data=factors_data,
                price_data=price_data,
                initial_capital=initial_capital,
                commission=commission,
                rebalance_freq=rebalance_freq,
                weighting_scheme=weighting_scheme
            )
            
            # 保存回测结果
            strategy_name = f"多因子策略_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            st.session_state.backtest_results[strategy_name] = result
            
            self.action_logger.log_action(
                "run_backtest", 
                f"执行回测: {strategy_name}"
            )
            
            st.success("回测完成！")
            
            # 显示回测结果
            self._display_backtest_results(result)
            
        except Exception as e:
            st.error(f"回测失败: {e}")
    
    def _display_backtest_results(self, result: Dict):
        """显示回测结果"""
        st.subheader("回测结果")
        
        # 关键指标
        performance = result.get('performance_metrics', {})
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("总收益率", f"{performance.get('total_return', 0):.2%}")
            st.metric("年化收益率", f"{performance.get('annualized_return', 0):.2%}")
        
        with col2:
            st.metric("夏普比率", f"{performance.get('sharpe_ratio', 0):.2f}")
            st.metric("最大回撤", f"{performance.get('max_drawdown', 0):.2%}")
        
        with col3:
            st.metric("胜率", f"{performance.get('win_rate', 0):.2%}")
            st.metric("卡玛比率", f"{performance.get('calmar_ratio', 0):.2f}")
        
        # 净值曲线图表
        portfolio_values = result.get('portfolio_values', pd.Series())
        if len(portfolio_values) > 0:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=portfolio_values.index,
                y=portfolio_values.values,
                mode='lines',
                name='投资组合净值'
            ))
            st.plotly_chart(fig)
    
    def _render_report_generation(self):
        """渲染报告生成界面"""
        st.header("📄 报告生成")
        
        # 报告类型选择
        report_type = st.radio(
            "报告类型",
            ["因子评估报告", "回测报告", "综合报告"]
        )
        
        # 输出格式选择
        output_format = st.selectbox(
            "输出格式",
            ["HTML", "PDF", "JSON"]
        )
        
        if report_type == "因子评估报告":
            self._generate_factor_report(output_format)
        elif report_type == "回测报告":
            self._generate_backtest_report(output_format)
        else:
            self._generate_comprehensive_report(output_format)
    
    def _generate_factor_report(self, output_format: str):
        """生成因子评估报告"""
        if not st.session_state.evaluation_results:
            st.warning("请先进行因子评估")
            return
        
        factor_names = list(st.session_state.evaluation_results.keys())
        selected_factor = st.selectbox("选择因子", factor_names)
        
        if st.button("生成报告", key="generate_factor_report_btn"):
            try:
                eval_result = st.session_state.evaluation_results[selected_factor]
                
                report_path = report_generator.generate_factor_evaluation_report(
                    evaluation_results=eval_result,
                    factor_name=selected_factor,
                    output_format=output_format.lower()
                )
                
                self.action_logger.log_action(
                    "generate_factor_report", 
                    f"生成因子报告: {selected_factor}"
                )
                
                st.success(f"报告已生成: {report_path}")
                
                # 提供下载链接
                with open(report_path, 'rb') as f:
                    st.download_button(
                        label="下载报告",
                        data=f,
                        file_name=os.path.basename(report_path)
                    )
                
            except Exception as e:
                st.error(f"报告生成失败: {e}")
    
    def _generate_backtest_report(self, output_format: str):
        """生成回测报告"""
        if not st.session_state.backtest_results:
            st.warning("请先执行回测")
            return
        
        strategy_names = list(st.session_state.backtest_results.keys())
        selected_strategy = st.selectbox("选择策略", strategy_names)
        
        if st.button("生成报告", key="generate_backtest_report_btn"):
            try:
                backtest_result = st.session_state.backtest_results[selected_strategy]
                
                report_path = report_generator.generate_backtest_report(
                    backtest_results=backtest_result,
                    strategy_name=selected_strategy,
                    output_format=output_format.lower()
                )
                
                self.action_logger.log_action(
                    "generate_backtest_report", 
                    f"生成回测报告: {selected_strategy}"
                )
                
                st.success(f"报告已生成: {report_path}")
                
                # 提供下载链接
                with open(report_path, 'rb') as f:
                    st.download_button(
                        label="下载报告",
                        data=f,
                        file_name=os.path.basename(report_path)
                    )
                
            except Exception as e:
                st.error(f"报告生成失败: {e}")
    
    def _generate_comprehensive_report(self, output_format: str):
        """生成综合报告"""
        st.info("综合报告功能开发中...")
    
    def _show_action_log(self):
        """显示操作日志"""
        st.subheader("📝 操作日志")
        
        logs = self.action_logger.get_recent_logs(50)
        
        if not logs:
            st.info("暂无操作记录")
            return
        
        # 显示日志表格
        log_data = []
        for log in logs:
            log_data.append({
                '时间': log['timestamp'],
                '操作类型': log['action_type'],
                '描述': log['description'],
                '用户': log.get('user', '未知')
            })
        
        df = pd.DataFrame(log_data)
        st.dataframe(df)
        
        # 导出日志选项
        if st.button("导出日志", key="export_logs_btn"):
            csv = df.to_csv(index=False)
            st.download_button(
                label="下载CSV",
                data=csv,
                file_name=f"action_log_{datetime.now().strftime('%Y%m%d')}.csv"
            )

# 全局应用实例
quant_factor_app = QuantFactorApp()

def main():
    """主函数"""
    app = QuantFactorApp()
    app.run()

if __name__ == "__main__":
    main()