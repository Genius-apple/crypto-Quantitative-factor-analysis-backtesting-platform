"""
回测引擎模块 - 核心回测逻辑
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Callable
import logging
from datetime import datetime, timedelta
import warnings

from .portfolio import portfolio_manager, position_sizer
from .performance import performance_analyzer, factor_backtest_analyzer, risk_manager
from ..config import settings

logger = logging.getLogger(__name__)

class BacktestEngine:
    """回测引擎 - 执行因子策略回测"""
    
    def __init__(self, initial_capital: float = 1000000.0,
                 transaction_cost: float = 0.001,
                 rebalance_frequency: str = "monthly",
                 weight_method: str = "equal_weight"):
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.rebalance_frequency = rebalance_frequency
        self.weight_method = weight_method
        
        # 回测结果存储
        self.results = {}
        self.current_date = None
        
    def run_single_factor_backtest(self, factor_values: pd.DataFrame,
                                  price_data: pd.DataFrame,
                                  factor_name: str = "unknown",
                                  benchmark_data: Optional[pd.DataFrame] = None) -> Dict:
        """
        运行单因子回测
        
        Args:
            factor_values: 因子值矩阵 (日期 × 资产)
            price_data: 价格数据 (日期 × 资产)
            factor_name: 因子名称
            benchmark_data: 基准数据
            
        Returns:
            Dict: 回测结果
        """
        logger.info(f"开始单因子回测: {factor_name}")
        
        try:
            # 对齐数据
            common_dates = factor_values.index.intersection(price_data.index)
            if len(common_dates) == 0:
                raise ValueError("因子数据和价格数据没有共同日期")
            
            # 初始化投资组合
            portfolio = PortfolioManager(
                initial_capital=self.initial_capital,
                rebalance_frequency=self.rebalance_frequency
            )
            
            # 存储回测数据
            portfolio_values = []
            benchmark_values = []
            dates = []
            
            # 按日期循环回测
            for i, date in enumerate(sorted(common_dates)):
                self.current_date = date
                
                try:
                    # 获取当前因子值和价格
                    current_factor = factor_values.loc[date]
                    current_prices = price_data.loc[date]
                    
                    # 检查再平衡条件
                    if self._should_rebalance(date, portfolio):
                        # 计算权重
                        weights = portfolio.calculate_weights(
                            current_factor, method=self.weight_method
                        )
                        
                        # 再平衡投资组合
                        rebalance_result = portfolio.rebalance_portfolio(
                            weights, current_prices, self.transaction_cost
                        )
                    
                    # 更新投资组合价值
                    total_value = portfolio.update_portfolio_value(current_prices, date)
                    portfolio_values.append(total_value)
                    dates.append(date)
                    
                    # 更新基准价值（如果有）
                    if benchmark_data is not None and date in benchmark_data.index:
                        benchmark_value = benchmark_data.loc[date].iloc[0]  # 假设基准是单列
                        benchmark_values.append(benchmark_value)
                    
                except Exception as e:
                    logger.warning(f"回测日期 {date} 失败: {e}")
                    continue
            
            # 创建回测结果序列
            portfolio_series = pd.Series(portfolio_values, index=dates)
            benchmark_series = pd.Series(benchmark_values, index=dates) if benchmark_values else None
            
            # 计算绩效指标
            performance_metrics = performance_analyzer.calculate_performance_metrics(
                portfolio_series, benchmark_series
            )
            
            # 汇总回测结果
            result = {
                'factor_name': factor_name,
                'portfolio_values': portfolio_series,
                'benchmark_values': benchmark_series,
                'performance_metrics': performance_metrics,
                'transaction_history': portfolio.transaction_history,
                'initial_capital': self.initial_capital,
                'final_value': portfolio_series.iloc[-1] if len(portfolio_series) > 0 else self.initial_capital,
                'total_return': performance_metrics.get('total_return', 0.0),
                'backtest_dates': dates
            }
            
            logger.info(f"单因子回测完成: {factor_name}, 总收益率: {result['total_return']:.2%}")
            
            return result
            
        except Exception as e:
            logger.error(f"单因子回测失败: {factor_name}, 错误: {e}")
            return {
                'factor_name': factor_name,
                'error': str(e),
                'portfolio_values': pd.Series(),
                'performance_metrics': {}
            }
    
    def run_multi_factor_backtest(self, factors_dict: Dict[str, pd.DataFrame],
                                 price_data: pd.DataFrame,
                                 combination_method: str = "equal_weight",
                                 benchmark_data: Optional[pd.DataFrame] = None) -> Dict:
        """
        运行多因子回测
        
        Args:
            factors_dict: 因子字典 {因子名: 因子值矩阵}
            price_data: 价格数据
            combination_method: 因子组合方法
            benchmark_data: 基准数据
            
        Returns:
            Dict: 多因子回测结果
        """
        logger.info(f"开始多因子回测，因子数量: {len(factors_dict)}")
        
        try:
            # 找到所有因子的共同日期
            common_dates = price_data.index
            for factor_values in factors_dict.values():
                common_dates = common_dates.intersection(factor_values.index)
            
            if len(common_dates) == 0:
                raise ValueError("因子数据和价格数据没有共同日期")
            
            # 初始化投资组合
            portfolio = PortfolioManager(
                initial_capital=self.initial_capital,
                rebalance_frequency=self.rebalance_frequency
            )
            
            # 存储回测数据
            portfolio_values = []
            benchmark_values = []
            dates = []
            factor_scores_history = {}
            
            # 按日期循环回测
            for i, date in enumerate(sorted(common_dates)):
                self.current_date = date
                
                try:
                    # 获取当前各因子值
                    current_factors = {}
                    for factor_name, factor_values in factors_dict.items():
                        if date in factor_values.index:
                            current_factors[factor_name] = factor_values.loc[date]
                    
                    if not current_factors:
                        continue
                    
                    # 组合因子得分
                    combined_scores = self._combine_factors(current_factors, combination_method)
                    current_prices = price_data.loc[date]
                    
                    # 检查再平衡条件
                    if self._should_rebalance(date, portfolio):
                        # 计算权重
                        weights = portfolio.calculate_weights(
                            combined_scores, method=self.weight_method
                        )
                        
                        # 再平衡投资组合
                        rebalance_result = portfolio.rebalance_portfolio(
                            weights, current_prices, self.transaction_cost
                        )
                    
                    # 更新投资组合价值
                    total_value = portfolio.update_portfolio_value(current_prices, date)
                    portfolio_values.append(total_value)
                    dates.append(date)
                    
                    # 存储因子得分历史
                    for factor_name, scores in current_factors.items():
                        if factor_name not in factor_scores_history:
                            factor_scores_history[factor_name] = []
                        factor_scores_history[factor_name].append(scores.mean())
                    
                    # 更新基准价值
                    if benchmark_data is not None and date in benchmark_data.index:
                        benchmark_value = benchmark_data.loc[date].iloc[0]
                        benchmark_values.append(benchmark_value)
                    
                except Exception as e:
                    logger.warning(f"多因子回测日期 {date} 失败: {e}")
                    continue
            
            # 创建结果序列
            portfolio_series = pd.Series(portfolio_values, index=dates)
            benchmark_series = pd.Series(benchmark_values, index=dates) if benchmark_values else None
            
            # 计算绩效指标
            performance_metrics = performance_analyzer.calculate_performance_metrics(
                portfolio_series, benchmark_series
            )
            
            # 汇总结果
            result = {
                'strategy_name': f"多因子组合_{combination_method}",
                'portfolio_values': portfolio_series,
                'benchmark_values': benchmark_series,
                'performance_metrics': performance_metrics,
                'factor_scores_history': factor_scores_history,
                'factors_used': list(factors_dict.keys()),
                'combination_method': combination_method,
                'transaction_history': portfolio.transaction_history,
                'initial_capital': self.initial_capital,
                'final_value': portfolio_series.iloc[-1] if len(portfolio_series) > 0 else self.initial_capital,
                'total_return': performance_metrics.get('total_return', 0.0),
                'backtest_dates': dates
            }
            
            logger.info(f"多因子回测完成，总收益率: {result['total_return']:.2%}")
            
            return result
            
        except Exception as e:
            logger.error(f"多因子回测失败: {e}")
            return {
                'strategy_name': f"多因子组合_{combination_method}",
                'error': str(e),
                'portfolio_values': pd.Series(),
                'performance_metrics': {}
            }
    
    def _should_rebalance(self, current_date: datetime, 
                         portfolio: PortfolioManager) -> bool:
        """判断是否需要再平衡"""
        # 首次交易
        if not portfolio.portfolio_value_history:
            return True
        
        # 根据频率判断
        last_rebalance = portfolio.portfolio_value_history[-1]['timestamp']
        
        if self.rebalance_frequency == "daily":
            return True
        elif self.rebalance_frequency == "weekly":
            return (current_date - last_rebalance).days >= 7
        elif self.rebalance_frequency == "monthly":
            return current_date.month != last_rebalance.month or current_date.year != last_rebalance.year
        elif self.rebalance_frequency == "quarterly":
            current_quarter = (current_date.month - 1) // 3 + 1
            last_quarter = (last_rebalance.month - 1) // 3 + 1
            return current_quarter != last_quarter or current_date.year != last_rebalance.year
        else:
            # 默认每月再平衡
            return current_date.month != last_rebalance.month or current_date.year != last_rebalance.year
    
    def _combine_factors(self, factors: Dict[str, pd.Series],
                        method: str) -> pd.Series:
        """组合多个因子"""
        from ..factor_building.formula import factor_combiner
        
        # 对齐资产
        common_assets = None
        for factor_scores in factors.values():
            if common_assets is None:
                common_assets = factor_scores.index
            else:
                common_assets = common_assets.intersection(factor_scores.index)
        
        if common_assets is None or len(common_assets) == 0:
            return pd.Series(dtype=float)
        
        # 对齐因子数据
        aligned_factors = {}
        for factor_name, factor_scores in factors.items():
            aligned_factors[factor_name] = factor_scores[common_assets]
        
        # 组合因子
        combined_scores = factor_combiner.combine_factors(
            aligned_factors, method=method
        )
        
        return combined_scores
    
    def compare_strategies(self, backtest_results: Dict[str, Dict]) -> pd.DataFrame:
        """
        比较多个策略的回测结果
        
        Args:
            backtest_results: 回测结果字典 {策略名: 回测结果}
            
        Returns:
            pd.DataFrame: 策略比较结果
        """
        comparison_results = []
        
        for strategy_name, result in backtest_results.items():
            try:
                portfolio_values = result.get('portfolio_values', pd.Series())
                performance_metrics = result.get('performance_metrics', {})
                
                comparison_result = {
                    'strategy_name': strategy_name,
                    **performance_metrics
                }
                
                # 添加额外信息
                comparison_result['final_value'] = result.get('final_value', 0.0)
                comparison_result['initial_capital'] = result.get('initial_capital', 0.0)
                comparison_result['backtest_days'] = len(portfolio_values)
                
                comparison_results.append(comparison_result)
                
            except Exception as e:
                logger.error(f"比较策略 {strategy_name} 失败: {e}")
                comparison_results.append({
                    'strategy_name': strategy_name,
                    'error': str(e)
                })
        
        return pd.DataFrame(comparison_results)

class ParameterOptimizer:
    """参数优化器 - 优化回测参数"""
    
    def __init__(self, optimization_metric: str = "sharpe_ratio"):
        self.optimization_metric = optimization_metric
    
    def optimize_single_factor(self, factor_values: pd.DataFrame,
                              price_data: pd.DataFrame,
                              parameter_grid: Dict[str, List]) -> Dict:
        """
        优化单因子参数
        
        Args:
            factor_values: 因子值矩阵
            price_data: 价格数据
            parameter_grid: 参数网格
            
        Returns:
            Dict: 优化结果
        """
        from itertools import product
        
        best_metric = -np.inf
        best_params = {}
        best_result = {}
        
        # 生成所有参数组合
        param_names = list(parameter_grid.keys())
        param_combinations = list(product(*parameter_grid.values()))
        
        logger.info(f"开始参数优化，参数组合数量: {len(param_combinations)}")
        
        for i, param_values in enumerate(param_combinations):
            params = dict(zip(param_names, param_values))
            
            try:
                # 创建回测引擎实例
                backtest_engine = BacktestEngine(**params)
                
                # 运行回测
                result = backtest_engine.run_single_factor_backtest(
                    factor_values, price_data, "optimized_factor"
                )
                
                # 获取优化指标
                performance_metrics = result.get('performance_metrics', {})
                metric_value = performance_metrics.get(self.optimization_metric, -np.inf)
                
                # 更新最佳结果
                if metric_value > best_metric:
                    best_metric = metric_value
                    best_params = params.copy()
                    best_result = result
                
                logger.info(f"参数优化进度: {i+1}/{len(param_combinations)}, "
                          f"当前最佳 {self.optimization_metric}: {best_metric:.4f}")
                
            except Exception as e:
                logger.warning(f"参数组合 {params} 回测失败: {e}")
                continue
        
        return {
            'best_params': best_params,
            'best_metric': best_metric,
            'best_result': best_result,
            'total_combinations': len(param_combinations),
            'successful_combinations': len(param_combinations) - param_combinations.count(None)
        }
    
    def optimize_factor_combination(self, factors_dict: Dict[str, pd.DataFrame],
                                   price_data: pd.DataFrame,
                                   combination_methods: List[str]) -> Dict:
        """
        优化因子组合方法
        
        Args:
            factors_dict: 因子字典
            price_data: 价格数据
            combination_methods: 组合方法列表
            
        Returns:
            Dict: 优化结果
        """
        best_metric = -np.inf
        best_method = ""
        best_result = {}
        
        for method in combination_methods:
            try:
                backtest_engine = BacktestEngine()
                
                result = backtest_engine.run_multi_factor_backtest(
                    factors_dict, price_data, method
                )
                
                performance_metrics = result.get('performance_metrics', {})
                metric_value = performance_metrics.get(self.optimization_metric, -np.inf)
                
                if metric_value > best_metric:
                    best_metric = metric_value
                    best_method = method
                    best_result = result
                
                logger.info(f"组合方法 {method} 优化完成, "
                          f"{self.optimization_metric}: {metric_value:.4f}")
                
            except Exception as e:
                logger.warning(f"组合方法 {method} 回测失败: {e}")
                continue
        
        return {
            'best_method': best_method,
            'best_metric': best_metric,
            'best_result': best_result,
            'methods_tested': combination_methods
        }

# 全局实例
backtest_engine = BacktestEngine()
parameter_optimizer = ParameterOptimizer()