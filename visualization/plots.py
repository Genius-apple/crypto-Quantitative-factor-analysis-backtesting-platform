"""
可视化绘图模块 - 生成各种因子分析和回测图表
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Union, Any
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

class FactorVisualizer:
    """因子可视化器 - 生成因子分析相关图表"""
    
    def __init__(self, theme: str = "plotly_white"):
        self.theme = theme
    
    def plot_ic_series(self, ic_series: pd.Series, 
                      title: str = "IC序列图") -> go.Figure:
        """
        绘制IC序列图
        
        Args:
            ic_series: IC序列
            title: 图表标题
            
        Returns:
            go.Figure: Plotly图表对象
        """
        fig = go.Figure()
        
        # 绘制IC序列
        fig.add_trace(go.Scatter(
            x=ic_series.index,
            y=ic_series.values,
            mode='lines',
            name='IC序列',
            line=dict(color='blue', width=2)
        ))
        
        # 添加零线
        fig.add_hline(y=0, line_dash="dash", line_color="red")
        
        # 添加滚动均值
        if len(ic_series) > 20:
            rolling_mean = ic_series.rolling(window=20).mean()
            fig.add_trace(go.Scatter(
                x=rolling_mean.index,
                y=rolling_mean.values,
                mode='lines',
                name='20日滚动均值',
                line=dict(color='orange', width=2, dash='dash')
            ))
        
        # 设置图表布局
        fig.update_layout(
            title=title,
            xaxis_title="日期",
            yaxis_title="IC值",
            template=self.theme,
            height=500,
            showlegend=True
        )
        
        return fig
    
    def plot_ic_distribution(self, ic_series: pd.Series,
                           title: str = "IC分布直方图") -> go.Figure:
        """
        绘制IC分布直方图
        
        Args:
            ic_series: IC序列
            title: 图表标题
            
        Returns:
            go.Figure: Plotly图表对象
        """
        # 移除缺失值
        ic_valid = ic_series.dropna()
        
        if len(ic_valid) == 0:
            return self._create_empty_plot("无有效IC数据")
        
        fig = go.Figure()
        
        # 绘制直方图
        fig.add_trace(go.Histogram(
            x=ic_valid.values,
            nbinsx=30,
            name='IC分布',
            marker_color='skyblue',
            opacity=0.7
        ))
        
        # 添加正态分布曲线
        x_norm = np.linspace(ic_valid.min(), ic_valid.max(), 100)
        y_norm = self._normal_pdf(x_norm, ic_valid.mean(), ic_valid.std())
        
        fig.add_trace(go.Scatter(
            x=x_norm,
            y=y_norm * len(ic_valid) * (ic_valid.max() - ic_valid.min()) / 30,
            mode='lines',
            name='正态分布',
            line=dict(color='red', width=2)
        ))
        
        # 设置图表布局
        fig.update_layout(
            title=title,
            xaxis_title="IC值",
            yaxis_title="频数",
            template=self.theme,
            height=400,
            showlegend=True
        )
        
        return fig
    
    def plot_factor_returns_heatmap(self, factor_returns: pd.DataFrame,
                                  title: str = "因子收益率热力图") -> go.Figure:
        """
        绘制因子收益率热力图
        
        Args:
            factor_returns: 因子收益率矩阵
            title: 图表标题
            
        Returns:
            go.Figure: Plotly图表对象
        """
        # 计算相关性矩阵
        correlation_matrix = factor_returns.corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=correlation_matrix.values,
            x=correlation_matrix.columns,
            y=correlation_matrix.index,
            colorscale='RdBu_r',
            zmid=0,
            hoverongaps=False,
            colorbar=dict(title="相关系数")
        ))
        
        # 设置图表布局
        fig.update_layout(
            title=title,
            xaxis_title="因子",
            yaxis_title="因子",
            template=self.theme,
            height=600,
            width=600
        )
        
        return fig
    
    def plot_factor_decay(self, decay_results: pd.DataFrame,
                         title: str = "IC衰减分析") -> go.Figure:
        """
        绘制IC衰减分析图
        
        Args:
            decay_results: 衰减分析结果
            title: 图表标题
            
        Returns:
            go.Figure: Plotly图表对象
        """
        fig = go.Figure()
        
        # 绘制IC均值
        fig.add_trace(go.Scatter(
            x=decay_results['holding_period'],
            y=decay_results['ic_mean'],
            mode='lines+markers',
            name='IC均值',
            line=dict(color='blue', width=3)
        ))
        
        # 绘制ICIR
        fig.add_trace(go.Scatter(
            x=decay_results['holding_period'],
            y=decay_results['ic_ir'],
            mode='lines+markers',
            name='ICIR',
            line=dict(color='red', width=3)
        ))
        
        # 设置图表布局
        fig.update_layout(
            title=title,
            xaxis_title="持有期(天)",
            yaxis_title="指标值",
            template=self.theme,
            height=500,
            showlegend=True
        )
        
        return fig
    
    def plot_factor_ranking(self, evaluation_results: pd.DataFrame,
                          metric: str = "overall_score",
                          title: str = "因子排名图") -> go.Figure:
        """
        绘制因子排名图
        
        Args:
            evaluation_results: 因子评估结果
            metric: 排名指标
            title: 图表标题
            
        Returns:
            go.Figure: Plotly图表对象
        """
        if metric not in evaluation_results.columns:
            logger.warning(f"指标 {metric} 不存在，使用综合评分")
            metric = "overall_score"
        
        # 按指标排序
        sorted_results = evaluation_results.sort_values(metric, ascending=True)
        
        fig = go.Figure()
        
        # 绘制条形图
        fig.add_trace(go.Bar(
            y=sorted_results['factor_name'],
            x=sorted_results[metric],
            orientation='h',
            marker_color='lightblue',
            text=sorted_results[metric].round(2),
            textposition='auto'
        ))
        
        # 设置图表布局
        fig.update_layout(
            title=title,
            xaxis_title=metric,
            yaxis_title="因子名称",
            template=self.theme,
            height=600,
            showlegend=False
        )
        
        return fig
    
    def plot_factor_distribution(self, factor_values: pd.Series,
                               title: str = "因子值分布") -> go.Figure:
        """
        绘制因子值分布图
        
        Args:
            factor_values: 因子值序列
            title: 图表标题
            
        Returns:
            go.Figure: Plotly图表对象
        """
        # 移除缺失值
        factor_valid = factor_values.dropna()
        
        if len(factor_valid) == 0:
            return self._create_empty_plot("无有效因子数据")
        
        fig = go.Figure()
        
        # 绘制直方图
        fig.add_trace(go.Histogram(
            x=factor_valid.values,
            nbinsx=50,
            name='因子分布',
            marker_color='lightcoral',
            opacity=0.7
        ))
        
        # 添加正态分布曲线
        x_norm = np.linspace(factor_valid.min(), factor_valid.max(), 100)
        y_norm = self._normal_pdf(x_norm, factor_valid.mean(), factor_valid.std())
        
        fig.add_trace(go.Scatter(
            x=x_norm,
            y=y_norm * len(factor_valid) * (factor_valid.max() - factor_valid.min()) / 50,
            mode='lines',
            name='正态分布',
            line=dict(color='blue', width=2)
        ))
        
        # 设置图表布局
        fig.update_layout(
            title=title,
            xaxis_title="因子值",
            yaxis_title="频数",
            template=self.theme,
            height=400,
            showlegend=True
        )
        
        return fig
    
    def plot_factor_returns_analysis(self, factor_returns: pd.DataFrame,
                                   title: str = "因子收益率分析") -> go.Figure:
        """
        绘制因子收益率分析图
        
        Args:
            factor_returns: 因子收益率数据
            title: 图表标题
            
        Returns:
            go.Figure: Plotly图表对象
        """
        # 创建子图
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('因子收益率序列', '收益率分布', 
                          '累计收益率', '收益率相关性'),
            vertical_spacing=0.1,
            horizontal_spacing=0.1
        )
        
        # 绘制因子收益率序列
        for i, column in enumerate(factor_returns.columns):
            fig.add_trace(
                go.Scatter(
                    x=factor_returns.index,
                    y=factor_returns[column],
                    mode='lines',
                    name=column,
                    line=dict(width=1)
                ),
                row=1, col=1
            )
        
        # 绘制收益率分布
        for i, column in enumerate(factor_returns.columns):
            fig.add_trace(
                go.Histogram(
                    x=factor_returns[column],
                    name=column,
                    opacity=0.6,
                    nbinsx=30
                ),
                row=1, col=2
            )
        
        # 绘制累计收益率
        cumulative_returns = (1 + factor_returns).cumprod()
        for i, column in enumerate(cumulative_returns.columns):
            fig.add_trace(
                go.Scatter(
                    x=cumulative_returns.index,
                    y=cumulative_returns[column],
                    mode='lines',
                    name=column,
                    line=dict(width=2)
                ),
                row=2, col=1
            )
        
        # 绘制相关性热力图
        correlation_matrix = factor_returns.corr()
        fig.add_trace(
            go.Heatmap(
                z=correlation_matrix.values,
                x=correlation_matrix.columns,
                y=correlation_matrix.index,
                colorscale='RdBu_r',
                zmid=0,
                showscale=True
            ),
            row=2, col=2
        )
        
        # 更新布局
        fig.update_layout(
            title=title,
            height=800,
            showlegend=True,
            template=self.theme
        )
        
        return fig
    
    def _normal_pdf(self, x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
        """计算正态分布概率密度函数"""
        return (1/(sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu)/sigma)**2)
    
    def _create_empty_plot(self, message: str) -> go.Figure:
        """创建空图表"""
        fig = go.Figure()
        fig.add_annotation(
            text=message,
            xref="paper", yref="paper",
            x=0.5, y=0.5, xanchor="center", yanchor="middle",
            showarrow=False,
            font=dict(size=16)
        )
        fig.update_layout(
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            template=self.theme
        )
        return fig

class BacktestVisualizer:
    """回测可视化器 - 生成回测结果相关图表"""
    
    def __init__(self, theme: str = "plotly_white"):
        self.theme = theme
    
    def plot_portfolio_value(self, portfolio_values: pd.Series,
                           benchmark_values: Optional[pd.Series] = None,
                           title: str = "投资组合净值曲线") -> go.Figure:
        """
        绘制投资组合净值曲线
        
        Args:
            portfolio_values: 投资组合价值序列
            benchmark_values: 基准组合价值序列
            title: 图表标题
            
        Returns:
            go.Figure: Plotly图表对象
        """
        fig = go.Figure()
        
        # 标准化为初始值1000
        portfolio_normalized = portfolio_values / portfolio_values.iloc[0] * 1000
        fig.add_trace(go.Scatter(
            x=portfolio_normalized.index,
            y=portfolio_normalized.values,
            mode='lines',
            name='投资组合',
            line=dict(color='blue', width=3)
        ))
        
        # 绘制基准（如果有）
        if benchmark_values is not None and len(benchmark_values) > 0:
            benchmark_normalized = benchmark_values / benchmark_values.iloc[0] * 1000
            fig.add_trace(go.Scatter(
                x=benchmark_normalized.index,
                y=benchmark_normalized.values,
                mode='lines',
                name='基准',
                line=dict(color='red', width=2, dash='dash')
            ))
        
        # 设置图表布局
        fig.update_layout(
            title=title,
            xaxis_title="日期",
            yaxis_title="净值",
            template=self.theme,
            height=500,
            showlegend=True
        )
        
        return fig
    
    def plot_drawdown(self, portfolio_values: pd.Series,
                     title: str = "回撤曲线") -> go.Figure:
        """
        绘制回撤曲线
        
        Args:
            portfolio_values: 投资组合价值序列
            title: 图表标题
            
        Returns:
            go.Figure: Plotly图表对象
        """
        # 计算回撤
        running_max = portfolio_values.expanding().max()
        drawdown = (portfolio_values - running_max) / running_max
        
        fig = go.Figure()
        
        # 绘制回撤曲线
        fig.add_trace(go.Scatter(
            x=drawdown.index,
            y=drawdown.values * 100,  # 转换为百分比
            mode='lines',
            name='回撤',
            line=dict(color='red', width=2),
            fill='tozeroy'
        ))
        
        # 设置图表布局
        fig.update_layout(
            title=title,
            xaxis_title="日期",
            yaxis_title="回撤(%)",
            template=self.theme,
            height=400,
            showlegend=True
        )
        
        return fig
    
    def plot_monthly_returns(self, portfolio_values: pd.Series,
                           title: str = "月度收益率热力图") -> go.Figure:
        """
        绘制月度收益率热力图
        
        Args:
            portfolio_values: 投资组合价值序列
            title: 图表标题
            
        Returns:
            go.Figure: Plotly图表对象
        """
        # 计算日收益率
        returns = portfolio_values.pct_change().dropna()
        
        # 转换为月度收益率
        monthly_returns = returns.resample('M').apply(lambda x: (1 + x).prod() - 1)
        
        # 创建月度热力图数据
        monthly_returns.index = pd.to_datetime(monthly_returns.index)
        monthly_returns['year'] = monthly_returns.index.year
        monthly_returns['month'] = monthly_returns.index.month
        
        # 创建数据透视表
        heatmap_data = monthly_returns.pivot_table(
            index='year', columns='month', values=monthly_returns.name
        )
        
        # 月份名称
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        
        fig = go.Figure(data=go.Heatmap(
            z=heatmap_data.values * 100,  # 转换为百分比
            x=month_names[:heatmap_data.shape[1]],
            y=heatmap_data.index,
            colorscale='RdBu',
            zmid=0,
            hoverongaps=False,
            colorbar=dict(title="收益率(%)")
        ))
        
        # 设置图表布局
        fig.update_layout(
            title=title,
            xaxis_title="月份",
            yaxis_title="年份",
            template=self.theme,
            height=400
        )
        
        return fig
    
    def plot_performance_comparison(self, comparison_results: pd.DataFrame,
                                  metric: str = "annualized_return",
                                  title: str = "策略绩效比较") -> go.Figure:
        """
        绘制策略绩效比较图
        
        Args:
            comparison_results: 策略比较结果
            metric: 比较指标
            title: 图表标题
            
        Returns:
            go.Figure: Plotly图表对象
        """
        if metric not in comparison_results.columns:
            logger.warning(f"指标 {metric} 不存在，使用年化收益率")
            metric = "annualized_return"
        
        fig = go.Figure()
        
        # 绘制条形图
        fig.add_trace(go.Bar(
            x=comparison_results['strategy_name'],
            y=comparison_results[metric],
            marker_color='lightgreen',
            text=comparison_results[metric].round(4),
            textposition='auto'
        ))
        
        # 设置图表布局
        fig.update_layout(
            title=title,
            xaxis_title="策略名称",
            yaxis_title=metric,
            template=self.theme,
            height=500,
            showlegend=False
        )
        
        return fig
    
    def plot_risk_return_scatter(self, comparison_results: pd.DataFrame,
                               title: str = "风险收益散点图") -> go.Figure:
        """
        绘制风险收益散点图
        
        Args:
            comparison_results: 策略比较结果
            title: 图表标题
            
        Returns:
            go.Figure: Plotly图表对象
        """
        fig = go.Figure()
        
        # 绘制散点图
        fig.add_trace(go.Scatter(
            x=comparison_results['annualized_volatility'],
            y=comparison_results['annualized_return'],
            mode='markers+text',
            text=comparison_results['strategy_name'],
            textposition="top center",
            marker=dict(
                size=15,
                color=comparison_results['sharpe_ratio'],
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="夏普比率")
            )
        ))
        
        # 设置图表布局
        fig.update_layout(
            title=title,
            xaxis_title="年化波动率",
            yaxis_title="年化收益率",
            template=self.theme,
            height=600,
            showlegend=False
        )
        
        return fig
    
    def plot_position_analysis(self, positions: pd.DataFrame,
                             title: str = "持仓分析") -> go.Figure:
        """
        绘制持仓分析图
        
        Args:
            positions: 持仓数据
            title: 图表标题
            
        Returns:
            go.Figure: Plotly图表对象
        """
        # 创建子图
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('持仓市值', '持仓权重', 
                          '持仓数量', '持仓盈亏'),
            vertical_spacing=0.1,
            horizontal_spacing=0.1
        )
        
        # 绘制持仓市值
        if 'market_value' in positions.columns:
            for symbol in positions['symbol'].unique():
                symbol_data = positions[positions['symbol'] == symbol]
                fig.add_trace(
                    go.Scatter(
                        x=symbol_data.index,
                        y=symbol_data['market_value'],
                        mode='lines',
                        name=f'{symbol} 市值'
                    ),
                    row=1, col=1
                )
        
        # 绘制持仓权重
        if 'weight' in positions.columns:
            for symbol in positions['symbol'].unique():
                symbol_data = positions[positions['symbol'] == symbol]
                fig.add_trace(
                    go.Scatter(
                        x=symbol_data.index,
                        y=symbol_data['weight'] * 100,  # 转换为百分比
                        mode='lines',
                        name=f'{symbol} 权重'
                    ),
                    row=1, col=2
                )
        
        # 绘制持仓数量
        if 'quantity' in positions.columns:
            for symbol in positions['symbol'].unique():
                symbol_data = positions[positions['symbol'] == symbol]
                fig.add_trace(
                    go.Scatter(
                        x=symbol_data.index,
                        y=symbol_data['quantity'],
                        mode='lines',
                        name=f'{symbol} 数量'
                    ),
                    row=2, col=1
                )
        
        # 绘制持仓盈亏
        if 'pnl' in positions.columns:
            for symbol in positions['symbol'].unique():
                symbol_data = positions[positions['symbol'] == symbol]
                fig.add_trace(
                    go.Scatter(
                        x=symbol_data.index,
                        y=symbol_data['pnl'],
                        mode='lines',
                        name=f'{symbol} 盈亏'
                    ),
                    row=2, col=2
                )
        
        # 更新布局
        fig.update_layout(
            title=title,
            height=800,
            showlegend=True,
            template=self.theme
        )
        
        return fig
    
    def plot_trading_analysis(self, trades: pd.DataFrame,
                            title: str = "交易分析") -> go.Figure:
        """
        绘制交易分析图
        
        Args:
            trades: 交易数据
            title: 图表标题
            
        Returns:
            go.Figure: Plotly图表对象
        """
        # 创建子图
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('交易频率', '交易盈亏分布', 
                          '交易规模', '交易方向分布'),
            vertical_spacing=0.1,
            horizontal_spacing=0.1
        )
        
        # 交易频率分析
        if 'timestamp' in trades.columns:
            trades['date'] = pd.to_datetime(trades['timestamp']).dt.date
            daily_trades = trades.groupby('date').size()
            fig.add_trace(
                go.Scatter(
                    x=daily_trades.index,
                    y=daily_trades.values,
                    mode='lines',
                    name='每日交易次数'
                ),
                row=1, col=1
            )
        
        # 交易盈亏分布
        if 'pnl' in trades.columns:
            fig.add_trace(
                go.Histogram(
                    x=trades['pnl'],
                    name='盈亏分布',
                    nbinsx=30,
                    marker_color='lightgreen'
                ),
                row=1, col=2
            )
        
        # 交易规模分析
        if 'quantity' in trades.columns and 'price' in trades.columns:
            trades['trade_value'] = trades['quantity'] * trades['price']
            fig.add_trace(
                go.Histogram(
                    x=trades['trade_value'],
                    name='交易规模',
                    nbinsx=30,
                    marker_color='lightblue'
                ),
                row=2, col=1
            )
        
        # 交易方向分布
        if 'side' in trades.columns:
            side_counts = trades['side'].value_counts()
            fig.add_trace(
                go.Bar(
                    x=side_counts.index,
                    y=side_counts.values,
                    name='交易方向',
                    marker_color=['green', 'red']
                ),
                row=2, col=2
            )
        
        # 更新布局
        fig.update_layout(
            title=title,
            height=800,
            showlegend=True,
            template=self.theme
        )
        
        return fig

class InteractiveDashboard:
    """交互式仪表板 - 创建交互式可视化界面"""
    
    def __init__(self):
        self.factor_visualizer = FactorVisualizer()
        self.backtest_visualizer = BacktestVisualizer()
    
    def create_factor_analysis_dashboard(self, factor_data: Dict) -> go.Figure:
        """
        创建因子分析仪表板
        
        Args:
            factor_data: 因子分析数据
            
        Returns:
            go.Figure: 包含多个子图的仪表板
        """
        # 创建2x2的子图布局
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('IC序列图', 'IC分布直方图', 
                          '因子相关性热力图', 'IC衰减分析'),
            vertical_spacing=0.1,
            horizontal_spacing=0.1
        )
        
        # 添加IC序列图
        if 'ic_series' in factor_data:
            ic_fig = self.factor_visualizer.plot_ic_series(factor_data['ic_series'])
            fig.add_trace(ic_fig.data[0], row=1, col=1)
        
        # 添加IC分布图
        if 'ic_series' in factor_data:
            dist_fig = self.factor_visualizer.plot_ic_distribution(factor_data['ic_series'])
            fig.add_trace(dist_fig.data[0], row=1, col=2)
        
        # 添加相关性热力图
        if 'factor_returns' in factor_data:
            heatmap_fig = self.factor_visualizer.plot_factor_returns_heatmap(factor_data['factor_returns'])
            fig.add_trace(heatmap_fig.data[0], row=2, col=1)
        
        # 添加IC衰减分析
        if 'decay_results' in factor_data:
            decay_fig = self.factor_visualizer.plot_factor_decay(factor_data['decay_results'])
            fig.add_trace(decay_fig.data[0], row=2, col=2)
        
        # 更新布局
        fig.update_layout(
            title="因子分析仪表板",
            height=800,
            showlegend=False,
            template="plotly_white"
        )
        
        return fig
    
    def create_backtest_dashboard(self, backtest_results: Dict) -> go.Figure:
        """
        创建回测结果仪表板
        
        Args:
            backtest_results: 回测结果数据
            
        Returns:
            go.Figure: 包含多个子图的仪表板
        """
        # 创建2x2的子图布局
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('净值曲线', '回撤曲线', 
                          '月度收益率热力图', '绩效指标比较'),
            vertical_spacing=0.1,
            horizontal_spacing=0.1
        )
        
        # 添加净值曲线
        if 'portfolio_values' in backtest_results:
            portfolio_fig = self.backtest_visualizer.plot_portfolio_value(
                backtest_results['portfolio_values'],
                backtest_results.get('benchmark_values')
            )
            fig.add_trace(portfolio_fig.data[0], row=1, col=1)
        
        # 添加回撤曲线
        if 'portfolio_values' in backtest_results:
            drawdown_fig = self.backtest_visualizer.plot_drawdown(backtest_results['portfolio_values'])
            fig.add_trace(drawdown_fig.data[0], row=1, col=2)
        
        # 添加月度收益率热力图
        if 'portfolio_values' in backtest_results:
            monthly_fig = self.backtest_visualizer.plot_monthly_returns(backtest_results['portfolio_values'])
            fig.add_trace(monthly_fig.data[0], row=2, col=1)
        
        # 更新布局
        fig.update_layout(
            title="回测结果仪表板",
            height=800,
            showlegend=False,
            template="plotly_white"
        )
        
        return fig

# 全局实例
factor_visualizer = FactorVisualizer()
backtest_visualizer = BacktestVisualizer()
interactive_dashboard = InteractiveDashboard()