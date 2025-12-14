"""
IC计算模块 - 计算信息系数及相关指标
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from scipy import stats
import warnings
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

class ICCalculator:
    """IC计算器 - 计算截面IC和时序IC"""
    
    def __init__(self, lookback_period: int = 252, 
                 ic_method: str = "spearman",
                 min_periods: int = 20):
        self.lookback_period = lookback_period
        self.ic_method = ic_method
        self.min_periods = min_periods
    
    def calculate_cross_sectional_ic(self, factor_values: pd.DataFrame, 
                                   forward_returns: pd.DataFrame) -> pd.Series:
        """
        计算截面IC（横截面IC）
        
        Args:
            factor_values: 因子值矩阵 (日期 × 资产)
            forward_returns: 未来收益率矩阵 (日期 × 资产)
            
        Returns:
            pd.Series: 截面IC序列
        """
        # 对齐数据
        common_dates = factor_values.index.intersection(forward_returns.index)
        factor_aligned = factor_values.loc[common_dates]
        returns_aligned = forward_returns.loc[common_dates]
        
        ic_series = pd.Series(index=common_dates, dtype=float)
        
        for date in common_dates:
            try:
                # 获取当天的因子值和未来收益率
                factor_today = factor_aligned.loc[date]
                returns_tomorrow = returns_aligned.loc[date]
                
                # 移除缺失值
                valid_mask = (~factor_today.isna()) & (~returns_tomorrow.isna())
                factor_valid = factor_today[valid_mask]
                returns_valid = returns_tomorrow[valid_mask]
                
                if len(factor_valid) < self.min_periods:
                    ic_series[date] = np.nan
                    continue
                
                # 计算IC
                if self.ic_method == "spearman":
                    ic = stats.spearmanr(factor_valid, returns_valid)[0]
                elif self.ic_method == "pearson":
                    ic = stats.pearsonr(factor_valid, returns_valid)[0]
                elif self.ic_method == "kendall":
                    ic = stats.kendalltau(factor_valid, returns_valid)[0]
                else:
                    raise ValueError(f"不支持的IC计算方法: {self.ic_method}")
                
                ic_series[date] = ic
                
            except (ValueError, TypeError, IndexError) as e:
                logger.warning(f"计算截面IC失败 (日期: {date}): {e}")
                ic_series[date] = np.nan
        
        return ic_series
    
    def calculate_time_series_ic(self, factor_series: pd.Series, 
                                return_series: pd.Series) -> pd.Series:
        """
        计算时序IC（时间序列IC）
        
        Args:
            factor_series: 单个资产的因子值序列
            return_series: 单个资产的未来收益率序列
            
        Returns:
            pd.Series: 滚动IC序列
        """
        # 对齐数据
        common_index = factor_series.index.intersection(return_series.index)
        factor_aligned = factor_series.loc[common_index]
        returns_aligned = return_series.loc[common_index]
        
        # 计算滚动IC
        ic_series = pd.Series(index=common_index, dtype=float)
        
        for i in range(len(common_index) - self.lookback_period + 1):
            end_idx = i + self.lookback_period
            
            factor_window = factor_aligned.iloc[i:end_idx]
            returns_window = returns_aligned.iloc[i:end_idx]
            
            # 移除缺失值
            valid_mask = (~factor_window.isna()) & (~returns_window.isna())
            factor_valid = factor_window[valid_mask]
            returns_valid = returns_window[valid_mask]
            
            if len(factor_valid) < self.min_periods:
                ic_series.iloc[end_idx-1] = np.nan
                continue
            
            try:
                if self.ic_method == "spearman":
                    ic = stats.spearmanr(factor_valid, returns_valid)[0]
                elif self.ic_method == "pearson":
                    ic = stats.pearsonr(factor_valid, returns_valid)[0]
                elif self.ic_method == "kendall":
                    ic = stats.kendalltau(factor_valid, returns_valid)[0]
                else:
                    raise ValueError(f"不支持的IC计算方法: {self.ic_method}")
                
                ic_series.iloc[end_idx-1] = ic
                
            except (ValueError, TypeError) as e:
                logger.warning(f"计算时序IC失败: {e}")
                ic_series.iloc[end_idx-1] = np.nan
        
        return ic_series
    
    def calculate_icir(self, ic_series: pd.Series) -> float:
        """
        计算ICIR（信息系数信息比率）
        
        Args:
            ic_series: IC序列
            
        Returns:
            float: ICIR值
        """
        ic_valid = ic_series.dropna()
        
        if len(ic_valid) == 0:
            return 0.0
        
        ic_mean = ic_valid.mean()
        ic_std = ic_valid.std()
        
        if ic_std == 0:
            return 0.0
        
        return ic_mean / ic_std
    
    def calculate_ic_statistics(self, ic_series: pd.Series) -> Dict[str, float]:
        """
        计算IC相关统计指标
        
        Args:
            ic_series: IC序列
            
        Returns:
            Dict: IC统计指标
        """
        ic_valid = ic_series.dropna()
        
        if len(ic_valid) == 0:
            return {
                'ic_mean': 0.0, 'ic_std': 0.0, 'ic_ir': 0.0,
                'ic_positive_ratio': 0.0, 'ic_skewness': 0.0, 
                'ic_kurtosis': 0.0, 'ic_abs_mean': 0.0,
                'valid_count': 0, 'total_count': len(ic_series)
            }
        
        return {
            'ic_mean': ic_valid.mean(),
            'ic_std': ic_valid.std(),
            'ic_ir': self.calculate_icir(ic_series),
            'ic_positive_ratio': (ic_valid > 0).mean(),
            'ic_skewness': ic_valid.skew(),
            'ic_kurtosis': ic_valid.kurtosis(),
            'ic_abs_mean': ic_valid.abs().mean(),
            'valid_count': len(ic_valid),
            'total_count': len(ic_series)
        }
    
    def calculate_decay_analysis(self, factor_values: pd.DataFrame,
                               forward_returns: Dict[int, pd.DataFrame]) -> pd.DataFrame:
        """
        计算IC衰减分析
        
        Args:
            factor_values: 因子值矩阵
            forward_returns: 不同持有期的未来收益率字典
            
        Returns:
            pd.DataFrame: IC衰减分析结果
        """
        decay_results = []
        
        for holding_period, returns_df in forward_returns.items():
            ic_series = self.calculate_cross_sectional_ic(factor_values, returns_df)
            ic_stats = self.calculate_ic_statistics(ic_series)
            
            decay_results.append({
                'holding_period': holding_period,
                **ic_stats
            })
        
        return pd.DataFrame(decay_results)

class FactorTester:
    """因子检验器 - 进行显著性检验和稳定性分析"""
    
    def __init__(self, significance_level: float = 0.05):
        self.significance_level = significance_level
    
    def test_ic_significance(self, ic_series: pd.Series) -> Dict[str, Union[float, bool]]:
        """
        检验IC的统计显著性
        
        Args:
            ic_series: IC序列
            
        Returns:
            Dict: 显著性检验结果
        """
        ic_valid = ic_series.dropna()
        
        if len(ic_valid) < 2:
            return {
                't_statistic': 0.0,
                'p_value': 1.0,
                'is_significant': False,
                'confidence_interval': (0.0, 0.0)
            }
        
        # t检验
        t_statistic, p_value = stats.ttest_1samp(ic_valid, 0)
        
        # 计算置信区间
        mean_ic = ic_valid.mean()
        std_ic = ic_valid.std()
        n = len(ic_valid)
        
        if n > 1:
            se = std_ic / np.sqrt(n)
            margin = stats.t.ppf(1 - self.significance_level/2, n-1) * se
            ci_lower = mean_ic - margin
            ci_upper = mean_ic + margin
        else:
            ci_lower = ci_upper = mean_ic
        
        return {
            't_statistic': t_statistic,
            'p_value': p_value,
            'is_significant': p_value < self.significance_level,
            'confidence_interval': (ci_lower, ci_upper),
            'sample_size': n
        }
    
    def test_stability(self, ic_series: pd.Series, 
                      window_size: int = 63) -> Dict[str, float]:
        """
        检验IC的稳定性
        
        Args:
            ic_series: IC序列
            window_size: 滚动窗口大小
            
        Returns:
            Dict: 稳定性检验结果
        """
        ic_valid = ic_series.dropna()
        
        if len(ic_valid) < window_size:
            return {
                'stability_ratio': 0.0,
                'rolling_ic_std': 0.0,
                'max_drawdown': 0.0,
                'consistency_score': 0.0
            }
        
        # 计算滚动IC均值
        rolling_ic = ic_valid.rolling(window=window_size).mean()
        
        # 稳定性比率（正IC比例）
        stability_ratio = (rolling_ic > 0).mean()
        
        # 滚动IC标准差
        rolling_ic_std = rolling_ic.std()
        
        # 最大回撤
        rolling_max = rolling_ic.expanding().max()
        drawdown = (rolling_ic - rolling_max) / rolling_max
        max_drawdown = drawdown.min()
        
        # 一致性得分
        positive_months = (ic_valid > 0).sum()
        total_months = len(ic_valid)
        consistency_score = positive_months / total_months if total_months > 0 else 0
        
        return {
            'stability_ratio': stability_ratio,
            'rolling_ic_std': rolling_ic_std,
            'max_drawdown': max_drawdown,
            'consistency_score': consistency_score
        }
    
    def test_monotonicity(self, factor_values: pd.DataFrame,
                         forward_returns: pd.DataFrame) -> Dict[str, float]:
        """
        检验因子的单调性
        
        Args:
            factor_values: 因子值矩阵
            forward_returns: 未来收益率矩阵
            
        Returns:
            Dict: 单调性检验结果
        """
        # 对齐数据
        common_dates = factor_values.index.intersection(forward_returns.index)
        
        monotonicity_scores = []
        
        for date in common_dates:
            try:
                factor_today = factor_values.loc[date]
                returns_tomorrow = forward_returns.loc[date]
                
                # 移除缺失值
                valid_mask = (~factor_today.isna()) & (~returns_tomorrow.isna())
                factor_valid = factor_today[valid_mask]
                returns_valid = returns_tomorrow[valid_mask]
                
                if len(factor_valid) < 5:  # 至少需要5个点
                    continue
                
                # 按因子值分组
                n_groups = min(5, len(factor_valid) // 3)  # 3-5组
                if n_groups < 2:
                    continue
                
                factor_quantiles = pd.qcut(factor_valid, n_groups, labels=False, duplicates='drop')
                group_returns = returns_valid.groupby(factor_quantiles).mean()
                
                # 计算Spearman秩相关系数
                monotonic_score = stats.spearmanr(range(len(group_returns)), group_returns.values)[0]
                monotonicity_scores.append(monotonic_score)
                
            except Exception as e:
                logger.warning(f"单调性检验失败 (日期: {date}): {e}")
                continue
        
        if monotonicity_scores:
            mean_score = np.mean(monotonicity_scores)
            positive_ratio = (np.array(monotonicity_scores) > 0).mean()
        else:
            mean_score = 0.0
            positive_ratio = 0.0
        
        return {
            'monotonicity_score': mean_score,
            'monotonic_positive_ratio': positive_ratio,
            'test_count': len(monotonicity_scores)
        }

# 全局实例
ic_calculator = ICCalculator()
factor_tester = FactorTester()