"""
因子评估器模块 - 综合评估因子质量
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
import logging
from datetime import datetime
from scipy import stats

from .ic_calculator import ic_calculator, factor_tester
from ..config import settings

logger = logging.getLogger(__name__)

class FactorEvaluator:
    """因子评估器 - 综合评估因子质量"""
    
    def __init__(self, score_weights: Optional[Dict[str, float]] = None):
        self.score_weights = score_weights or settings.FACTOR_SCORE_WEIGHTS
        
    def evaluate_factor(self, factor_values: pd.DataFrame, 
                       forward_returns: pd.DataFrame,
                       factor_name: str = "unknown") -> Dict[str, Union[float, Dict]]:
        """
        综合评估单个因子
        
        Args:
            factor_values: 因子值矩阵
            forward_returns: 未来收益率矩阵
            factor_name: 因子名称
            
        Returns:
            Dict: 综合评估结果
        """
        evaluation_results = {}
        
        try:
            # 1. 计算IC指标
            ic_series = ic_calculator.calculate_cross_sectional_ic(factor_values, forward_returns)
            ic_stats = ic_calculator.calculate_ic_statistics(ic_series)
            
            # 2. 显著性检验
            significance_results = factor_tester.test_ic_significance(ic_series)
            
            # 3. 稳定性检验
            stability_results = factor_tester.test_stability(ic_series)
            
            # 4. 单调性检验
            monotonicity_results = factor_tester.test_monotonicity(factor_values, forward_returns)
            
            # 5. 计算因子换手率
            turnover_results = self._calculate_turnover(factor_values)
            
            # 6. 计算因子独特性
            uniqueness_results = self._calculate_uniqueness(factor_values, forward_returns)
            
            # 7. 综合评分
            overall_score = self._calculate_overall_score(
                ic_stats, significance_results, stability_results,
                monotonicity_results, turnover_results, uniqueness_results
            )
            
            # 汇总结果
            evaluation_results = {
                'factor_name': factor_name,
                'overall_score': overall_score,
                'ic_analysis': {
                    'ic_series': ic_series,
                    'ic_statistics': ic_stats
                },
                'significance_test': significance_results,
                'stability_test': stability_results,
                'monotonicity_test': monotonicity_results,
                'turnover_analysis': turnover_results,
                'uniqueness_analysis': uniqueness_results,
                'evaluation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
            
            logger.info(f"因子 {factor_name} 评估完成，综合评分: {overall_score:.2f}")
            
        except Exception as e:
            logger.error(f"评估因子 {factor_name} 失败: {e}")
            evaluation_results = {
                'factor_name': factor_name,
                'overall_score': 0.0,
                'error': str(e)
            }
        
        return evaluation_results
    
    def evaluate_multiple_factors(self, factors_dict: Dict[str, pd.DataFrame],
                                 forward_returns: pd.DataFrame) -> pd.DataFrame:
        """
        批量评估多个因子
        
        Args:
            factors_dict: 因子字典 {因子名: 因子值矩阵}
            forward_returns: 未来收益率矩阵
            
        Returns:
            pd.DataFrame: 评估结果汇总
        """
        evaluation_results = []
        
        for factor_name, factor_values in factors_dict.items():
            try:
                result = self.evaluate_factor(factor_values, forward_returns, factor_name)
                
                # 提取关键指标
                summary = {
                    'factor_name': factor_name,
                    'overall_score': result['overall_score'],
                    'ic_mean': result['ic_analysis']['ic_statistics']['ic_mean'],
                    'ic_ir': result['ic_analysis']['ic_statistics']['ic_ir'],
                    'ic_positive_ratio': result['ic_analysis']['ic_statistics']['ic_positive_ratio'],
                    'is_significant': result['significance_test']['is_significant'],
                    'stability_ratio': result['stability_test']['stability_ratio'],
                    'monotonicity_score': result['monotonicity_test']['monotonicity_score'],
                    'turnover_rate': result['turnover_analysis']['avg_turnover'],
                    'uniqueness_score': result['uniqueness_analysis']['uniqueness_score']
                }
                
                evaluation_results.append(summary)
                
            except Exception as e:
                logger.error(f"评估因子 {factor_name} 失败: {e}")
                evaluation_results.append({
                    'factor_name': factor_name,
                    'overall_score': 0.0,
                    'error': str(e)
                })
        
        return pd.DataFrame(evaluation_results)
    
    def _calculate_turnover(self, factor_values: pd.DataFrame) -> Dict[str, float]:
        """计算因子换手率"""
        try:
            # 计算秩相关系数的变化
            rank_correlations = []
            
            dates = factor_values.index.sort_values()
            for i in range(1, len(dates)):
                date_today = dates[i]
                date_yesterday = dates[i-1]
                
                factor_today = factor_values.loc[date_today]
                factor_yesterday = factor_values.loc[date_yesterday]
                
                # 对齐数据
                common_assets = factor_today.index.intersection(factor_yesterday.index)
                if len(common_assets) < 2:
                    continue
                
                factor_today_aligned = factor_today[common_assets]
                factor_yesterday_aligned = factor_yesterday[common_assets]
                
                # 计算秩相关系数
                try:
                    rank_corr = stats.spearmanr(factor_yesterday_aligned, factor_today_aligned)[0]
                    if not np.isnan(rank_corr):
                        rank_correlations.append(rank_corr)
                except:
                    continue
            
            if rank_correlations:
                avg_rank_corr = np.mean(rank_correlations)
                turnover_rate = 1 - avg_rank_corr  # 换手率 = 1 - 平均秩相关系数
            else:
                turnover_rate = 1.0
            
            return {
                'avg_turnover': turnover_rate,
                'stability_score': 1 - turnover_rate  # 稳定性得分
            }
            
        except Exception as e:
            logger.warning(f"计算换手率失败: {e}")
            return {'avg_turnover': 1.0, 'stability_score': 0.0}
    
    def _calculate_uniqueness(self, factor_values: pd.DataFrame,
                             forward_returns: pd.DataFrame) -> Dict[str, float]:
        """计算因子独特性"""
        try:
            # 这里简化实现，实际应用中需要与其他因子比较
            # 可以使用主成分分析等方法计算因子独特性
            
            # 计算因子值与收益率的非线性关系（作为独特性的代理）
            uniqueness_scores = []
            
            dates = factor_values.index.intersection(forward_returns.index)
            
            for date in dates:
                factor_today = factor_values.loc[date]
                returns_tomorrow = forward_returns.loc[date]
                
                # 对齐数据
                common_assets = factor_today.index.intersection(returns_tomorrow.index)
                if len(common_assets) < 10:
                    continue
                
                factor_aligned = factor_today[common_assets]
                returns_aligned = returns_tomorrow[common_assets]
                
                # 计算分位数组合收益率
                try:
                    n_quantiles = 5
                    factor_quantiles = pd.qcut(factor_aligned, n_quantiles, labels=False, duplicates='drop')
                    
                    if len(factor_quantiles.unique()) < 2:
                        continue
                    
                    group_returns = returns_aligned.groupby(factor_quantiles).mean()
                    
                    # 计算组合收益率的方差（作为独特性的度量）
                    return_variance = group_returns.var()
                    uniqueness_scores.append(return_variance)
                    
                except Exception as e:
                    continue
            
            if uniqueness_scores:
                avg_uniqueness = np.mean(uniqueness_scores)
                # 归一化到0-1范围
                uniqueness_score = min(avg_uniqueness * 100, 1.0)
            else:
                uniqueness_score = 0.0
            
            return {
                'uniqueness_score': uniqueness_score,
                'test_count': len(uniqueness_scores)
            }
            
        except Exception as e:
            logger.warning(f"计算独特性失败: {e}")
            return {'uniqueness_score': 0.0, 'test_count': 0}
    
    def _calculate_overall_score(self, ic_stats: Dict, significance_results: Dict,
                               stability_results: Dict, monotonicity_results: Dict,
                               turnover_results: Dict, uniqueness_results: Dict) -> float:
        """计算综合评分"""
        scores = {}
        
        # IC均值得分 (0-1)
        ic_mean = abs(ic_stats['ic_mean'])
        scores['ic_mean'] = min(ic_mean * 10, 1.0)  # 假设IC均值在0.1以上为优秀
        
        # ICIR得分 (0-1)
        ic_ir = abs(ic_stats['ic_ir'])
        scores['ic_ir'] = min(ic_ir, 1.0)  # ICIR通常在0-1范围内
        
        # 稳定性得分 (0-1)
        stability_ratio = stability_results['stability_ratio']
        scores['ic_stability'] = stability_ratio
        
        # 换手率得分 (0-1，换手率越低得分越高)
        turnover_rate = turnover_results['avg_turnover']
        scores['turnover'] = 1 - min(turnover_rate, 1.0)
        
        # 独特性得分 (0-1)
        uniqueness_score = uniqueness_results['uniqueness_score']
        scores['uniqueness'] = uniqueness_score
        
        # 显著性加分
        if significance_results['is_significant']:
            significance_bonus = 0.1
        else:
            significance_bonus = 0.0
        
        # 单调性加分
        monotonicity_bonus = monotonicity_results['monotonicity_score'] * 0.1
        
        # 计算加权总分
        total_score = 0.0
        for metric, weight in self.score_weights.items():
            if metric in scores:
                total_score += scores[metric] * weight
        
        # 添加奖励分
        total_score += significance_bonus + monotonicity_bonus
        
        # 确保总分在0-100范围内
        total_score = max(0, min(total_score * 100, 100))
        
        return total_score

class FactorRanker:
    """因子排序器 - 根据评估结果对因子进行排序"""
    
    def __init__(self, ranking_metrics: Optional[List[str]] = None):
        self.ranking_metrics = ranking_metrics or [
            'overall_score', 'ic_ir', 'ic_mean', 'stability_ratio'
        ]
    
    def rank_factors(self, evaluation_results: pd.DataFrame,
                    method: str = "composite") -> pd.DataFrame:
        """
        对因子进行排序
        
        Args:
            evaluation_results: 评估结果DataFrame
            method: 排序方法 (composite, ic_ir, ic_mean, etc.)
            
        Returns:
            pd.DataFrame: 排序后的结果
        """
        df_sorted = evaluation_results.copy()
        
        if method == "composite":
            # 综合排序（基于多个指标）
            df_sorted = df_sorted.sort_values('overall_score', ascending=False)
        elif method in df_sorted.columns:
            # 按单个指标排序
            df_sorted = df_sorted.sort_values(method, ascending=False)
        else:
            # 默认按综合评分排序
            df_sorted = df_sorted.sort_values('overall_score', ascending=False)
        
        # 添加排名
        df_sorted['rank'] = range(1, len(df_sorted) + 1)
        
        return df_sorted
    
    def select_top_factors(self, evaluation_results: pd.DataFrame,
                          n_top: int = 10,
                          min_score: float = 50.0) -> pd.DataFrame:
        """
        选择顶级因子
        
        Args:
            evaluation_results: 评估结果
            n_top: 选择前N个因子
            min_score: 最低评分要求
            
        Returns:
            pd.DataFrame: 顶级因子列表
        """
        # 过滤低分因子
        filtered_results = evaluation_results[
            evaluation_results['overall_score'] >= min_score
        ].copy()
        
        # 排序
        ranked_results = self.rank_factors(filtered_results)
        
        # 选择前N个
        top_factors = ranked_results.head(min(n_top, len(ranked_results)))
        
        return top_factors

# 全局实例
factor_evaluator = FactorEvaluator()
factor_ranker = FactorRanker()