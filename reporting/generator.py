"""
报告生成模块 - 生成因子评估报告和回测报告
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any
import logging
from datetime import datetime
import os
import json
import warnings

from ..visualization.plots import factor_visualizer, backtest_visualizer
from ..config import settings

logger = logging.getLogger(__name__)

class ReportGenerator:
    """报告生成器 - 生成因子评估和回测报告"""
    
    def __init__(self, output_dir: str = "reports"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def generate_factor_evaluation_report(self, evaluation_results: Dict,
                                        factor_name: str,
                                        output_format: str = "html") -> str:
        """
        生成因子评估报告
        
        Args:
            evaluation_results: 因子评估结果
            factor_name: 因子名称
            output_format: 输出格式 (html, pdf, json)
            
        Returns:
            str: 报告文件路径
        """
        logger.info(f"生成因子评估报告: {factor_name}")
        
        try:
            # 创建报告内容
            report_content = self._create_factor_report_content(evaluation_results, factor_name)
            
            # 生成可视化图表
            charts = self._generate_factor_charts(evaluation_results)
            
            # 根据格式生成报告
            if output_format == "html":
                file_path = self._generate_html_report(report_content, charts, factor_name, "factor")
            elif output_format == "pdf":
                file_path = self._generate_pdf_report(report_content, charts, factor_name, "factor")
            elif output_format == "json":
                file_path = self._generate_json_report(evaluation_results, factor_name)
            else:
                raise ValueError(f"不支持的输出格式: {output_format}")
            
            logger.info(f"因子评估报告已生成: {file_path}")
            return file_path
            
        except Exception as e:
            logger.error(f"生成因子评估报告失败: {e}")
            raise
    
    def generate_backtest_report(self, backtest_results: Dict,
                               strategy_name: str,
                               output_format: str = "html") -> str:
        """
        生成回测报告
        
        Args:
            backtest_results: 回测结果
            strategy_name: 策略名称
            output_format: 输出格式
            
        Returns:
            str: 报告文件路径
        """
        logger.info(f"生成回测报告: {strategy_name}")
        
        try:
            # 创建报告内容
            report_content = self._create_backtest_report_content(backtest_results, strategy_name)
            
            # 生成可视化图表
            charts = self._generate_backtest_charts(backtest_results)
            
            # 根据格式生成报告
            if output_format == "html":
                file_path = self._generate_html_report(report_content, charts, strategy_name, "backtest")
            elif output_format == "pdf":
                file_path = self._generate_pdf_report(report_content, charts, strategy_name, "backtest")
            elif output_format == "json":
                file_path = self._generate_json_report(backtest_results, strategy_name)
            else:
                raise ValueError(f"不支持的输出格式: {output_format}")
            
            logger.info(f"回测报告已生成: {file_path}")
            return file_path
            
        except Exception as e:
            logger.error(f"生成回测报告失败: {e}")
            raise
    
    def generate_comparison_report(self, comparison_results: pd.DataFrame,
                                 output_format: str = "html") -> str:
        """
        生成策略比较报告
        
        Args:
            comparison_results: 策略比较结果
            output_format: 输出格式
            
        Returns:
            str: 报告文件路径
        """
        logger.info("生成策略比较报告")
        
        try:
            # 创建报告内容
            report_content = self._create_comparison_report_content(comparison_results)
            
            # 生成可视化图表
            charts = self._generate_comparison_charts(comparison_results)
            
            # 根据格式生成报告
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_name = f"strategy_comparison_{timestamp}"
            
            if output_format == "html":
                file_path = self._generate_html_report(report_content, charts, report_name, "comparison")
            elif output_format == "pdf":
                file_path = self._generate_pdf_report(report_content, charts, report_name, "comparison")
            elif output_format == "json":
                file_path = self._generate_json_report(comparison_results.to_dict(), report_name)
            else:
                raise ValueError(f"不支持的输出格式: {output_format}")
            
            logger.info(f"策略比较报告已生成: {file_path}")
            return file_path
            
        except Exception as e:
            logger.error(f"生成策略比较报告失败: {e}")
            raise
    
    def _create_factor_report_content(self, evaluation_results: Dict, factor_name: str) -> Dict[str, Any]:
        """创建因子报告内容"""
        # 提取关键指标
        ic_stats = evaluation_results.get('ic_analysis', {}).get('ic_statistics', {})
        significance = evaluation_results.get('significance_test', {})
        stability = evaluation_results.get('stability_test', {})
        monotonicity = evaluation_results.get('monotonicity_test', {})
        
        content = {
            'report_type': 'factor_evaluation',
            'factor_name': factor_name,
            'generation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'overall_score': evaluation_results.get('overall_score', 0.0),
            'ic_metrics': {
                'ic_mean': ic_stats.get('ic_mean', 0.0),
                'ic_ir': ic_stats.get('ic_ir', 0.0),
                'ic_positive_ratio': ic_stats.get('ic_positive_ratio', 0.0),
                'ic_abs_mean': ic_stats.get('ic_abs_mean', 0.0)
            },
            'significance_metrics': {
                'is_significant': significance.get('is_significant', False),
                'p_value': significance.get('p_value', 1.0),
                't_statistic': significance.get('t_statistic', 0.0)
            },
            'stability_metrics': {
                'stability_ratio': stability.get('stability_ratio', 0.0),
                'max_drawdown': stability.get('max_drawdown', 0.0),
                'consistency_score': stability.get('consistency_score', 0.0)
            },
            'monotonicity_metrics': {
                'monotonicity_score': monotonicity.get('monotonicity_score', 0.0),
                'monotonic_positive_ratio': monotonicity.get('monotonic_positive_ratio', 0.0)
            }
        }
        
        return content
    
    def _create_backtest_report_content(self, backtest_results: Dict, strategy_name: str) -> Dict[str, Any]:
        """创建回测报告内容"""
        performance_metrics = backtest_results.get('performance_metrics', {})
        
        content = {
            'report_type': 'backtest',
            'strategy_name': strategy_name,
            'generation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'initial_capital': backtest_results.get('initial_capital', 0.0),
            'final_value': backtest_results.get('final_value', 0.0),
            'total_return': performance_metrics.get('total_return', 0.0),
            'performance_metrics': {
                'annualized_return': performance_metrics.get('annualized_return', 0.0),
                'annualized_volatility': performance_metrics.get('annualized_volatility', 0.0),
                'sharpe_ratio': performance_metrics.get('sharpe_ratio', 0.0),
                'sortino_ratio': performance_metrics.get('sortino_ratio', 0.0),
                'max_drawdown': performance_metrics.get('max_drawdown', 0.0),
                'calmar_ratio': performance_metrics.get('calmar_ratio', 0.0)
            },
            'risk_metrics': {
                'var_95': performance_metrics.get('var_95', 0.0),
                'cvar_95': performance_metrics.get('cvar_95', 0.0),
                'win_rate': performance_metrics.get('win_rate', 0.0)
            },
            'backtest_period': {
                'start_date': backtest_results.get('backtest_dates', [])[0] if backtest_results.get('backtest_dates') else None,
                'end_date': backtest_results.get('backtest_dates', [])[-1] if backtest_results.get('backtest_dates') else None,
                'total_days': performance_metrics.get('total_days', 0)
            }
        }
        
        return content
    
    def _create_comparison_report_content(self, comparison_results: pd.DataFrame) -> Dict[str, Any]:
        """创建比较报告内容"""
        content = {
            'report_type': 'strategy_comparison',
            'generation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'strategies_count': len(comparison_results),
            'comparison_results': comparison_results.to_dict('records'),
            'summary': {
                'best_strategy': comparison_results.loc[comparison_results['annualized_return'].idxmax(), 'strategy_name'] if len(comparison_results) > 0 else None,
                'worst_strategy': comparison_results.loc[comparison_results['annualized_return'].idxmin(), 'strategy_name'] if len(comparison_results) > 0 else None,
                'avg_return': comparison_results['annualized_return'].mean() if len(comparison_results) > 0 else 0.0,
                'avg_sharpe': comparison_results['sharpe_ratio'].mean() if len(comparison_results) > 0 else 0.0
            }
        }
        
        return content
    
    def _generate_factor_charts(self, evaluation_results: Dict) -> Dict[str, Any]:
        """生成因子分析图表"""
        charts = {}
        
        try:
            # IC序列图
            if 'ic_analysis' in evaluation_results:
                ic_series = evaluation_results['ic_analysis']['ic_series']
                charts['IC序列图'] = factor_visualizer.plot_ic_series(ic_series)
            
            # IC分布图
            if 'ic_analysis' in evaluation_results:
                ic_series = evaluation_results['ic_analysis']['ic_series']
                charts['IC分布直方图'] = factor_visualizer.plot_ic_distribution(ic_series)
            
            # 因子收益率分析图
            if 'factor_returns' in evaluation_results:
                factor_returns = evaluation_results['factor_returns']
                charts['因子收益率分析'] = factor_visualizer.plot_factor_returns_analysis(factor_returns)
            
            # IC衰减分析图
            if 'decay_analysis' in evaluation_results:
                decay_results = evaluation_results['decay_analysis']
                charts['IC衰减分析'] = factor_visualizer.plot_factor_decay(decay_results)
            
            # 因子值分布图
            if 'factor_values' in evaluation_results:
                factor_values = evaluation_results['factor_values']
                charts['因子值分布'] = factor_visualizer.plot_factor_distribution(factor_values)
            
        except Exception as e:
            logger.warning(f"生成因子图表失败: {e}")
        
        return charts
    
    def _generate_backtest_charts(self, backtest_results: Dict) -> Dict[str, Any]:
        """生成回测图表"""
        charts = {}
        
        try:
            # 净值曲线
            if 'portfolio_values' in backtest_results:
                portfolio_values = backtest_results['portfolio_values']
                benchmark_values = backtest_results.get('benchmark_values')
                charts['投资组合净值曲线'] = backtest_visualizer.plot_portfolio_value(
                    portfolio_values, benchmark_values
                )
            
            # 回撤曲线
            if 'portfolio_values' in backtest_results:
                portfolio_values = backtest_results['portfolio_values']
                charts['回撤曲线'] = backtest_visualizer.plot_drawdown(portfolio_values)
            
            # 月度收益率热力图
            if 'portfolio_values' in backtest_results:
                portfolio_values = backtest_results['portfolio_values']
                charts['月度收益率热力图'] = backtest_visualizer.plot_monthly_returns(portfolio_values)
            
            # 持仓分析图
            if 'positions' in backtest_results:
                positions = backtest_results['positions']
                charts['持仓分析'] = backtest_visualizer.plot_position_analysis(positions)
            
            # 交易分析图
            if 'trades' in backtest_results:
                trades = backtest_results['trades']
                charts['交易分析'] = backtest_visualizer.plot_trading_analysis(trades)
            
        except Exception as e:
            logger.warning(f"生成回测图表失败: {e}")
        
        return charts
    
    def _generate_comparison_charts(self, comparison_results: pd.DataFrame) -> Dict[str, Any]:
        """生成比较图表"""
        charts = {}
        
        try:
            # 绩效比较图
            charts['performance_comparison'] = backtest_visualizer.plot_performance_comparison(
                comparison_results
            )
            
            # 风险收益散点图
            charts['risk_return_scatter'] = backtest_visualizer.plot_risk_return_scatter(
                comparison_results
            )
            
        except Exception as e:
            logger.warning(f"生成比较图表失败: {e}")
        
        return charts
    
    def _generate_html_report(self, content: Dict, charts: Dict, 
                            report_name: str, report_type: str) -> str:
        """生成HTML报告"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{report_type}_{report_name}_{timestamp}.html"
        file_path = os.path.join(self.output_dir, filename)
        
        # 创建HTML内容
        html_content = self._create_html_content(content, charts, report_type)
        
        # 写入文件
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        return file_path
    
    def _create_html_content(self, content: Dict, charts: Dict, report_type: str) -> str:
        """创建HTML内容"""
        # 基础HTML模板
        html_template = """
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>{title}</title>
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; }}
                .section {{ margin: 20px 0; }}
                .metric-card {{ 
                    background-color: #f9f9f9; 
                    padding: 15px; 
                    margin: 10px; 
                    border-radius: 5px;
                    display: inline-block;
                    width: 200px;
                }}
                .chart-container {{ margin: 20px 0; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>{title}</h1>
                <p>生成时间: {generation_date}</p>
            </div>
            
            {metrics_section}
            {charts_section}
        </body>
        </html>
        """
        
        # 创建指标部分
        metrics_html = self._create_metrics_html(content)
        
        # 创建图表部分
        charts_html = self._create_charts_html(charts)
        
        # 设置标题
        if report_type == "factor":
            title = f"因子评估报告 - {content.get('factor_name', 'Unknown')}"
        elif report_type == "backtest":
            title = f"回测报告 - {content.get('strategy_name', 'Unknown')}"
        else:
            title = "策略比较报告"
        
        return html_template.format(
            title=title,
            generation_date=content.get('generation_date', ''),
            metrics_section=metrics_html,
            charts_section=charts_html
        )
    
    def _create_metrics_html(self, content: Dict) -> str:
        """创建指标HTML"""
        metrics_html = "<div class='section'><h2>关键指标</h2>"
        
        # 总体评分
        if 'overall_score' in content:
            score = content['overall_score']
            color = '#28a745' if score >= 0.7 else '#ffc107' if score >= 0.5 else '#dc3545'
            metrics_html += f"""
            <div class="metric-card">
                <h3>综合评分</h3>
                <p style="font-size: 24px; color: {color};">{score:.2f}</p>
            </div>
            """
        
        # IC指标
        if 'ic_metrics' in content:
            for metric, value in content['ic_metrics'].items():
                metrics_html += f"""
                <div class="metric-card">
                    <h3>{self._get_metric_display_name(metric)}</h3>
                    <p style="font-size: 18px;">{value:.4f}</p>
                </div>
                """
        
        # 绩效指标
        if 'performance_metrics' in content:
            for metric, value in content['performance_metrics'].items():
                metrics_html += f"""
                <div class="metric-card">
                    <h3>{self._get_metric_display_name(metric)}</h3>
                    <p style="font-size: 18px;">{value:.4f}</p>
                </div>
                """
        
        # 风险指标
        if 'risk_metrics' in content:
            for metric, value in content['risk_metrics'].items():
                metrics_html += f"""
                <div class="metric-card">
                    <h3>{self._get_metric_display_name(metric)}</h3>
                    <p style="font-size: 18px;">{value:.4f}</p>
                </div>
                """
        
        # 显著性指标
        if 'significance_metrics' in content:
            significance = content['significance_metrics']
            is_significant = significance.get('is_significant', False)
            p_value = significance.get('p_value', 1.0)
            
            significance_html = "<span style='color: green;'>显著</span>" if is_significant else "<span style='color: red;'>不显著</span>"
            
            metrics_html += f"""
            <div class="metric-card">
                <h3>显著性检验</h3>
                <p style="font-size: 18px;">{significance_html}</p>
                <p style="font-size: 14px;">p值: {p_value:.4f}</p>
            </div>
            """
        
        metrics_html += "</div>"
        return metrics_html
    
    def _get_metric_display_name(self, metric: str) -> str:
        """获取指标显示名称"""
        metric_names = {
            'ic_mean': 'IC均值',
            'ic_ir': 'ICIR',
            'ic_positive_ratio': 'IC正比率',
            'ic_abs_mean': 'IC绝对值均值',
            'annualized_return': '年化收益率',
            'annualized_volatility': '年化波动率',
            'sharpe_ratio': '夏普比率',
            'sortino_ratio': '索提诺比率',
            'max_drawdown': '最大回撤',
            'calmar_ratio': '卡玛比率',
            'var_95': 'VaR(95%)',
            'cvar_95': 'CVaR(95%)',
            'win_rate': '胜率'
        }
        return metric_names.get(metric, metric)
    
    def _create_charts_html(self, charts: Dict) -> str:
        """创建图表HTML"""
        if not charts:
            return "<div class='section'><p>无可用图表数据</p></div>"
        
        charts_html = "<div class='section'><h2>图表分析</h2>"
        
        for chart_name, chart_fig in charts.items():
            chart_json = chart_fig.to_json()
            charts_html += f"""
            <div class="chart-container">
                <h3>{chart_name}</h3>
                <div id="chart-{chart_name}"></div>
                <script>
                    var chartData = {chart_json};
                    Plotly.newPlot('chart-{chart_name}', chartData.data, chartData.layout);
                </script>
            </div>
            """
        
        charts_html += "</div>"
        return charts_html
    
    def _generate_pdf_report(self, content: Dict, charts: Dict, 
                           report_name: str, report_type: str) -> str:
        """生成PDF报告（简化实现）"""
        # 在实际应用中，可以使用reportlab或weasyprint等库生成PDF
        # 这里简化实现，生成HTML后转换为PDF
        
        html_file = self._generate_html_report(content, charts, report_name, report_type)
        pdf_file = html_file.replace('.html', '.pdf')
        
        # 在实际应用中，这里应该调用PDF转换工具
        logger.warning("PDF生成功能需要安装额外的依赖库")
        
        return pdf_file
    
    def _generate_json_report(self, data: Dict, report_name: str) -> str:
        """生成JSON报告"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{report_name}_{timestamp}.json"
        file_path = os.path.join(self.output_dir, filename)
        
        # 添加元数据
        report_data = {
            'metadata': {
                'report_type': 'quantitative_analysis',
                'generation_date': datetime.now().isoformat(),
                'version': '1.0'
            },
            'data': data
        }
        
        # 写入JSON文件
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
        
        return file_path

# 全局实例
report_generator = ReportGenerator()