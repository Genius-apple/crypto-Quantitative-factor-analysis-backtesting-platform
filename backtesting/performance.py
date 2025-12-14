"""
绩效评估模块 - 计算回测绩效指标
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
import logging
from datetime import datetime, timedelta
import warnings

logger = logging.getLogger(__name__)

class PerformanceAnalyzer:
    """绩效分析器 - 计算投资组合绩效指标"""
    
    def __init__(self, risk_free_rate: float = 0.02):
        self.risk_free_rate = risk_free_rate  # 年化无风险利率
    
    def calculate_performance_metrics(self, portfolio_values: pd.Series,
                                    benchmark_values: Optional[pd.Series] = None) -> Dict[str, float]:
        """
        计算综合绩效指标
        
        Args:
            portfolio_values: 投资组合价值序列
            benchmark_values: 基准组合价值序列
            
        Returns:
            Dict: 绩效指标字典
        """
        if len(portfolio_values) < 2:
            return self._empty_metrics()
        
        try:
            # 计算收益率序列
            returns = self._calculate_returns(portfolio_values)
            
            # 基础指标
            metrics = self._calculate_basic_metrics(returns, portfolio_values)
            
            # 风险调整指标
            risk_metrics = self._calculate_risk_adjusted_metrics(returns)
            metrics.update(risk_metrics)
            
            # 回撤指标
            drawdown_metrics = self._calculate_drawdown_metrics(portfolio_values)
            metrics.update(drawdown_metrics)
            
            # 与基准比较（如果有）
            if benchmark_values is not None and len(benchmark_values) > 1:
                benchmark_returns = self._calculate_returns(benchmark_values)
                comparison_metrics = self._calculate_comparison_metrics(returns, benchmark_returns)
                metrics.update(comparison_metrics)
            
            return metrics
            
        except Exception as e:
            logger.error(f"计算绩效指标失败: {e}")
            return self._empty_metrics()
    
    def _calculate_returns(self, values: pd.Series) -> pd.Series:
        """计算收益率序列"""
        returns = values.pct_change().dropna()
        return returns
    
    def _calculate_basic_metrics(self, returns: pd.Series, values: pd.Series) -> Dict[str, float]:
        """计算基础绩效指标"""
        # 总收益率
        total_return = (values.iloc[-1] / values.iloc[0]) - 1
        
        # 年化收益率
        days_in_period = (returns.index[-1] - returns.index[0]).days
        years = max(days_in_period / 365.25, 1/365.25)  # 至少1天
        annualized_return = (1 + total_return) ** (1/years) - 1
        
        # 年化波动率
        annualized_volatility = returns.std() * np.sqrt(252)
        
        return {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'annualized_volatility': annualized_volatility,
            'total_days': days_in_period,
            'final_value': values.iloc[-1],
            'initial_value': values.iloc[0]
        }
    
    def _calculate_risk_adjusted_metrics(self, returns: pd.Series) -> Dict[str, float]:
        """计算风险调整指标"""
        # 夏普比率
        excess_returns = returns - (self.risk_free_rate / 252)
        sharpe_ratio = excess_returns.mean() / excess_returns.std() * np.sqrt(252)
        
        # 索提诺比率（只考虑下行风险）
        downside_returns = returns[returns < 0]
        if len(downside_returns) > 0:
            downside_deviation = downside_returns.std()
            sortino_ratio = (returns.mean() - self.risk_free_rate/252) / downside_deviation * np.sqrt(252)
        else:
            sortino_ratio = np.inf
        
        # 卡玛比率（收益/最大回撤）
        # 这里先占位，实际计算需要完整的回撤数据
        calmar_ratio = 0.0
        
        # 信息比率（相对于基准）
        # 这里先占位，需要基准数据
        information_ratio = 0.0
        
        return {
            'sharpe_ratio': sharpe_ratio if not np.isnan(sharpe_ratio) else 0.0,
            'sortino_ratio': sortino_ratio if not np.isinf(sortino_ratio) else 0.0,
            'calmar_ratio': calmar_ratio,
            'information_ratio': information_ratio
        }
    
    def _calculate_drawdown_metrics(self, values: pd.Series) -> Dict[str, float]:
        """计算回撤指标"""
        # 计算回撤序列
        running_max = values.expanding().max()
        drawdowns = (values - running_max) / running_max
        
        # 最大回撤
        max_drawdown = drawdowns.min()
        
        # 平均回撤（只考虑负回撤）
        negative_drawdowns = drawdowns[drawdowns < 0]
        avg_drawdown = negative_drawdowns.mean() if len(negative_drawdowns) > 0 else 0.0
        
        # 回撤持续时间
        drawdown_durations = self._calculate_drawdown_durations(drawdowns)
        
        return {
            'max_drawdown': max_drawdown,
            'avg_drawdown': avg_drawdown,
            'max_drawdown_duration': drawdown_durations['max_duration'],
            'avg_drawdown_duration': drawdown_durations['avg_duration']
        }
    
    def _calculate_drawdown_durations(self, drawdowns: pd.Series) -> Dict[str, float]:
        """计算回撤持续时间"""
        durations = []
        current_duration = 0
        
        for drawdown in drawdowns:
            if drawdown < 0:
                current_duration += 1
            else:
                if current_duration > 0:
                    durations.append(current_duration)
                    current_duration = 0
        
        # 处理最后一个回撤
        if current_duration > 0:
            durations.append(current_duration)
        
        if durations:
            max_duration = max(durations)
            avg_duration = np.mean(durations)
        else:
            max_duration = 0
            avg_duration = 0
        
        return {
            'max_duration': max_duration,
            'avg_duration': avg_duration
        }
    
    def _calculate_comparison_metrics(self, portfolio_returns: pd.Series, 
                                    benchmark_returns: pd.Series) -> Dict[str, float]:
        """计算与基准的比较指标"""
        # 对齐数据
        common_index = portfolio_returns.index.intersection(benchmark_returns.index)
        portfolio_aligned = portfolio_returns.loc[common_index]
        benchmark_aligned = benchmark_returns.loc[common_index]
        
        if len(common_index) < 2:
            return {}
        
        # 超额收益
        excess_returns = portfolio_aligned - benchmark_aligned
        
        # 信息比率
        information_ratio = excess_returns.mean() / excess_returns.std() * np.sqrt(252)
        
        # 跟踪误差
        tracking_error = excess_returns.std() * np.sqrt(252)
        
        # 胜率（跑赢基准的天数比例）
        win_rate = (excess_returns > 0).mean()
        
        # Beta系数
        try:
            covariance = np.cov(portfolio_aligned, benchmark_aligned)[0, 1]
            benchmark_variance = benchmark_aligned.var()
            beta = covariance / benchmark_variance if benchmark_variance > 0 else 0.0
        except:
            beta = 0.0
        
        # Alpha系数
        alpha = excess_returns.mean() * 252 - beta * self.risk_free_rate
        
        return {
            'information_ratio': information_ratio if not np.isnan(information_ratio) else 0.0,
            'tracking_error': tracking_error,
            'win_rate': win_rate,
            'beta': beta,
            'alpha': alpha
        }
    
    def _empty_metrics(self) -> Dict[str, float]:
        """返回空的绩效指标"""
        return {
            'total_return': 0.0, 'annualized_return': 0.0, 'annualized_volatility': 0.0,
            'sharpe_ratio': 0.0, 'sortino_ratio': 0.0, 'calmar_ratio': 0.0,
            'max_drawdown': 0.0, 'avg_drawdown': 0.0, 'max_drawdown_duration': 0.0,
            'information_ratio': 0.0, 'tracking_error': 0.0, 'win_rate': 0.0,
            'beta': 0.0, 'alpha': 0.0, 'total_days': 0, 'final_value': 0.0, 'initial_value': 0.0
        }

class FactorBacktestAnalyzer:
    """因子回测分析器 - 专门分析因子策略的回测结果"""
    
    def __init__(self):
        self.performance_analyzer = PerformanceAnalyzer()
    
    def analyze_factor_strategy(self, factor_returns: pd.Series,
                               portfolio_returns: pd.Series,
                               factor_exposure: pd.Series) -> Dict[str, float]:
        """
        分析因子策略表现
        
        Args:
            factor_returns: 因子收益率序列
            portfolio_returns: 投资组合收益率序列
            factor_exposure: 因子暴露序列
            
        Returns:
            Dict: 因子策略分析结果
        """
        # 对齐数据
        common_index = factor_returns.index.intersection(portfolio_returns.index)
        factor_aligned = factor_returns.loc[common_index]
        portfolio_aligned = portfolio_returns.loc[common_index]
        
        if len(common_index) < 2:
            return {}
        
        # 因子收益率与组合收益率的相关性
        factor_correlation = factor_aligned.corr(portfolio_aligned)
        
        # 因子暴露与组合收益率的相关性
        exposure_correlation = factor_exposure.loc[common_index].corr(portfolio_aligned)
        
        # 因子择时能力
        timing_ability = self._calculate_timing_ability(factor_aligned, portfolio_aligned)
        
        # 因子选股能力
        selection_ability = self._calculate_selection_ability(factor_aligned, portfolio_aligned)
        
        return {
            'factor_correlation': factor_correlation if not np.isnan(factor_correlation) else 0.0,
            'exposure_correlation': exposure_correlation if not np.isnan(exposure_correlation) else 0.0,
            'timing_ability': timing_ability,
            'selection_ability': selection_ability
        }
    
    def _calculate_timing_ability(self, factor_returns: pd.Series,
                                 portfolio_returns: pd.Series) -> float:
        """计算因子择时能力"""
        # 简单的择时能力度量：因子收益为正时组合收益的平均值
        positive_factor_days = factor_returns > 0
        
        if positive_factor_days.sum() > 0:
            timing_return = portfolio_returns[positive_factor_days].mean()
        else:
            timing_return = 0.0
        
        return timing_return
    
    def _calculate_selection_ability(self, factor_returns: pd.Series,
                                    portfolio_returns: pd.Series) -> float:
        """计算因子选股能力"""
        # 选股能力：因子收益与组合收益的协方差
        try:
            covariance = np.cov(factor_returns, portfolio_returns)[0, 1]
            return covariance
        except:
            return 0.0
    
    def analyze_multiple_factors(self, factor_results: Dict[str, Dict]) -> pd.DataFrame:
        """
        分析多个因子的回测结果
        
        Args:
            factor_results: 因子回测结果字典
            
        Returns:
            pd.DataFrame: 多因子分析结果
        """
        analysis_results = []
        
        for factor_name, results in factor_results.items():
            try:
                # 提取关键指标
                portfolio_values = results.get('portfolio_values', pd.Series())
                benchmark_values = results.get('benchmark_values', None)
                
                # 计算绩效指标
                metrics = self.performance_analyzer.calculate_performance_metrics(
                    portfolio_values, benchmark_values
                )
                
                # 添加因子特定指标
                factor_metrics = results.get('factor_metrics', {})
                
                analysis_result = {
                    'factor_name': factor_name,
                    **metrics,
                    **factor_metrics
                }
                
                analysis_results.append(analysis_result)
                
            except Exception as e:
                logger.error(f"分析因子 {factor_name} 失败: {e}")
                analysis_results.append({
                    'factor_name': factor_name,
                    'error': str(e)
                })
        
        return pd.DataFrame(analysis_results)

class RiskManager:
    """风险管理器 - 监控和管理投资组合风险"""
    
    def __init__(self, max_drawdown_limit: float = 0.20,
                 volatility_limit: float = 0.30,
                 var_confidence: float = 0.95):
        self.max_drawdown_limit = max_drawdown_limit
        self.volatility_limit = volatility_limit
        self.var_confidence = var_confidence
    
    def calculate_var(self, returns: pd.Series, 
                      confidence_level: float = None) -> float:
        """
        计算在险价值 (VaR)
        
        Args:
            returns: 收益率序列
            confidence_level: 置信水平
            
        Returns:
            float: VaR值
        """
        confidence_level = confidence_level or self.var_confidence
        
        if len(returns) == 0:
            return 0.0
        
        # 历史模拟法计算VaR
        var = -np.percentile(returns, (1 - confidence_level) * 100)
        
        return var
    
    def calculate_cvar(self, returns: pd.Series,
                      confidence_level: float = None) -> float:
        """
        计算条件在险价值 (CVaR)
        
        Args:
            returns: 收益率序列
            confidence_level: 置信水平
            
        Returns:
            float: CVaR值
        """
        confidence_level = confidence_level or self.var_confidence
        
        if len(returns) == 0:
            return 0.0
        
        # 计算VaR
        var = self.calculate_var(returns, confidence_level)
        
        # 计算CVaR（超过VaR的损失的平均值）
        tail_losses = returns[returns < -var]
        
        if len(tail_losses) > 0:
            cvar = -tail_losses.mean()
        else:
            cvar = var  # 如果没有尾部损失，CVaR等于VaR
        
        return cvar
    
    def check_risk_limits(self, portfolio_values: pd.Series,
                         returns: pd.Series) -> Dict[str, bool]:
        """
        检查风险限制
        
        Args:
            portfolio_values: 投资组合价值序列
            returns: 收益率序列
            
        Returns:
            Dict: 风险限制检查结果
        """
        # 计算当前回撤
        current_value = portfolio_values.iloc[-1]
        running_max = portfolio_values.expanding().max()
        current_drawdown = (current_value - running_max.iloc[-1]) / running_max.iloc[-1]
        
        # 计算当前波动率
        if len(returns) >= 20:
            current_volatility = returns.tail(20).std() * np.sqrt(252)
        else:
            current_volatility = 0.0
        
        # 检查限制
        drawdown_violation = current_drawdown < -self.max_drawdown_limit
        volatility_violation = current_volatility > self.volatility_limit
        
        return {
            'drawdown_violation': drawdown_violation,
            'volatility_violation': volatility_violation,
            'current_drawdown': current_drawdown,
            'current_volatility': current_volatility
        }

# 全局实例
performance_analyzer = PerformanceAnalyzer()
factor_backtest_analyzer = FactorBacktestAnalyzer()
risk_manager = RiskManager()