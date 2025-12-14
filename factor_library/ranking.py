"""
因子排名系统 - 实现因子多维度排名和筛选
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any
import logging
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)

class RankingCriteria(Enum):
    """排名标准"""
    COMPREHENSIVE_SCORE = "comprehensive_score"
    PREDICTIVENESS = "predictiveness"
    STABILITY = "stability"
    MONOTONICITY = "monotonicity"
    DIVERSIFICATION = "diversification"
    ROBUSTNESS = "robustness"
    IC_MEAN = "ic_mean"
    IC_IR = "ic_ir"
    RECENCY = "recency"

@dataclass
class FilterCondition:
    """筛选条件"""
    field: str
    operator: str  # '>', '>=', '<', '<=', '==', '!=', 'in', 'not in'
    value: Any

class FactorRankingSystem:
    """因子排名系统"""
    
    def __init__(self):
        pass
    
    def rank_factors(self, factors_data: List[Dict], 
                    criteria: RankingCriteria = RankingCriteria.COMPREHENSIVE_SCORE,
                    ascending: bool = False,
                    limit: int = None) -> pd.DataFrame:
        """
        对因子进行排名
        
        Args:
            factors_data: 因子数据列表
            criteria: 排名标准
            ascending: 是否升序排列
            limit: 返回结果数量限制
            
        Returns:
            pd.DataFrame: 排名结果
        """
        if not factors_data:
            return pd.DataFrame()
        
        try:
            # 转换为DataFrame
            df = pd.DataFrame(factors_data)
            
            # 根据标准排序
            sort_column = self._get_sort_column(criteria)
            
            if sort_column not in df.columns:
                logger.warning(f"排序列 {sort_column} 不存在，使用默认排序")
                sort_column = 'comprehensive_score'
            
            # 排序
            df_sorted = df.sort_values(by=sort_column, ascending=ascending)
            
            # 添加排名
            df_sorted['rank'] = range(1, len(df_sorted) + 1)
            
            # 限制结果数量
            if limit is not None:
                df_sorted = df_sorted.head(limit)
            
            return df_sorted.reset_index(drop=True)
            
        except Exception as e:
            logger.error(f"因子排名失败: {e}")
            raise
    
    def filter_factors(self, factors_data: List[Dict], 
                      conditions: List[FilterCondition]) -> List[Dict]:
        """
        筛选因子
        
        Args:
            factors_data: 因子数据列表
            conditions: 筛选条件
            
        Returns:
            List[Dict]: 筛选结果
        """
        if not factors_data or not conditions:
            return factors_data
        
        try:
            filtered_factors = factors_data.copy()
            
            for condition in conditions:
                filtered_factors = self._apply_filter_condition(
                    filtered_factors, condition
                )
            
            return filtered_factors
            
        except Exception as e:
            logger.error(f"因子筛选失败: {e}")
            raise
    
    def multi_criteria_ranking(self, factors_data: List[Dict],
                             criteria_weights: Dict[RankingCriteria, float]) -> pd.DataFrame:
        """
        多标准排名
        
        Args:
            factors_data: 因子数据列表
            criteria_weights: 标准权重映射
            
        Returns:
            pd.DataFrame: 排名结果
        """
        if not factors_data:
            return pd.DataFrame()
        
        try:
            df = pd.DataFrame(factors_data)
            
            # 计算综合得分
            composite_scores = []
            
            for _, factor_data in df.iterrows():
                composite_score = 0.0
                total_weight = 0.0
                
                for criteria, weight in criteria_weights.items():
                    sort_column = self._get_sort_column(criteria)
                    
                    if sort_column in factor_data and pd.notna(factor_data[sort_column]):
                        # 标准化得分 (0-1范围)
                        normalized_score = self._normalize_score(
                            df[sort_column], factor_data[sort_column]
                        )
                        composite_score += normalized_score * weight
                        total_weight += weight
                
                if total_weight > 0:
                    composite_score /= total_weight
                
                composite_scores.append(composite_score)
            
            df['composite_score'] = composite_scores
            
            # 按综合得分排序
            df_sorted = df.sort_values(by='composite_score', ascending=False)
            df_sorted['rank'] = range(1, len(df_sorted) + 1)
            
            return df_sorted.reset_index(drop=True)
            
        except Exception as e:
            logger.error(f"多标准排名失败: {e}")
            raise
    
    def get_top_factors_by_category(self, factors_data: List[Dict], 
                                  categories: List[str],
                                  top_n: int = 5) -> Dict[str, List[Dict]]:
        """
        按类别获取顶级因子
        
        Args:
            factors_data: 因子数据列表
            categories: 类别列表
            top_n: 每个类别返回的因子数量
            
        Returns:
            Dict[str, List[Dict]]: 按类别分组的顶级因子
        """
        if not factors_data:
            return {}
        
        try:
            result = {}
            
            for category in categories:
                # 筛选属于该类别的因子
                category_factors = [
                    factor for factor in factors_data 
                    if category in factor.get('tags', [])
                ]
                
                if category_factors:
                    # 按综合得分排序
                    ranked_factors = self.rank_factors(
                        category_factors, 
                        RankingCriteria.COMPREHENSIVE_SCORE,
                        ascending=False,
                        limit=top_n
                    )
                    
                    result[category] = ranked_factors.to_dict('records')
                else:
                    result[category] = []
            
            return result
            
        except Exception as e:
            logger.error(f"按类别获取顶级因子失败: {e}")
            raise
    
    def compare_factors(self, factor1_data: Dict, factor2_data: Dict) -> Dict[str, Any]:
        """
        比较两个因子
        
        Args:
            factor1_data: 因子1数据
            factor2_data: 因子2数据
            
        Returns:
            Dict[str, Any]: 比较结果
        """
        try:
            comparison = {}
            
            # 关键指标比较
            key_metrics = [
                'comprehensive_score', 'predictiveness_score', 
                'stability_score', 'monotonicity_score'
            ]
            
            for metric in key_metrics:
                if metric in factor1_data and metric in factor2_data:
                    value1 = factor1_data[metric]
                    value2 = factor2_data[metric]
                    
                    comparison[metric] = {
                        'factor1': value1,
                        'factor2': value2,
                        'difference': value1 - value2,
                        'better_factor': 'factor1' if value1 > value2 else 'factor2'
                    }
            
            # 总体评价
            factor1_score = factor1_data.get('comprehensive_score', 0)
            factor2_score = factor2_data.get('comprehensive_score', 0)
            
            if factor1_score > factor2_score:
                overall_verdict = "因子1更优"
            elif factor1_score < factor2_score:
                overall_verdict = "因子2更优"
            else:
                overall_verdict = "两者相当"
            
            comparison['overall_verdict'] = overall_verdict
            comparison['recommendation'] = self._generate_recommendation(comparison)
            
            return comparison
            
        except Exception as e:
            logger.error(f"因子比较失败: {e}")
            raise
    
    def get_ranking_statistics(self, ranked_factors: pd.DataFrame) -> Dict[str, Any]:
        """
        获取排名统计信息
        
        Args:
            ranked_factors: 排名后的因子数据
            
        Returns:
            Dict[str, Any]: 统计信息
        """
        if ranked_factors.empty:
            return {}
        
        try:
            stats = {}
            
            # 基本统计
            stats['total_factors'] = len(ranked_factors)
            stats['average_score'] = ranked_factors['comprehensive_score'].mean()
            stats['score_std'] = ranked_factors['comprehensive_score'].std()
            
            # 分数分布
            score_ranges = [(0.9, 1.0), (0.8, 0.9), (0.7, 0.8), 
                          (0.6, 0.7), (0.5, 0.6), (0.0, 0.5)]
            
            score_distribution = {}
            for min_score, max_score in score_ranges:
                count = len(ranked_factors[
                    (ranked_factors['comprehensive_score'] >= min_score) & 
                    (ranked_factors['comprehensive_score'] < max_score)
                ])
                score_distribution[f"{min_score}-{max_score}"] = count
            
            stats['score_distribution'] = score_distribution
            
            # 顶级因子信息
            top_5 = ranked_factors.head(5)
            stats['top_factors'] = {
                'names': top_5['factor_name'].tolist(),
                'scores': top_5['comprehensive_score'].tolist()
            }
            
            # 相关性分析（如果有多维数据）
            numeric_columns = ranked_factors.select_dtypes(include=[np.number]).columns
            if len(numeric_columns) > 1:
                correlation_matrix = ranked_factors[numeric_columns].corr()
                stats['correlation_matrix'] = correlation_matrix.to_dict()
            
            return stats
            
        except Exception as e:
            logger.error(f"获取排名统计失败: {e}")
            raise
    
    def _get_sort_column(self, criteria: RankingCriteria) -> str:
        """获取排序列名"""
        mapping = {
            RankingCriteria.COMPREHENSIVE_SCORE: 'comprehensive_score',
            RankingCriteria.PREDICTIVENESS: 'predictiveness_score',
            RankingCriteria.STABILITY: 'stability_score',
            RankingCriteria.MONOTONICITY: 'monotonicity_score',
            RankingCriteria.DIVERSIFICATION: 'diversification_score',
            RankingCriteria.ROBUSTNESS: 'robustness_score',
            RankingCriteria.IC_MEAN: 'ic_mean',
            RankingCriteria.IC_IR: 'ic_ir',
            RankingCriteria.RECENCY: 'created_time'
        }
        return mapping.get(criteria, 'comprehensive_score')
    
    def _apply_filter_condition(self, factors_data: List[Dict], 
                              condition: FilterCondition) -> List[Dict]:
        """应用单个筛选条件"""
        filtered = []
        
        for factor in factors_data:
            if condition.field not in factor:
                continue
            
            field_value = factor[condition.field]
            
            # 应用操作符
            if condition.operator == '>':
                if field_value > condition.value:
                    filtered.append(factor)
            elif condition.operator == '>=':
                if field_value >= condition.value:
                    filtered.append(factor)
            elif condition.operator == '<':
                if field_value < condition.value:
                    filtered.append(factor)
            elif condition.operator == '<=':
                if field_value <= condition.value:
                    filtered.append(factor)
            elif condition.operator == '==':
                if field_value == condition.value:
                    filtered.append(factor)
            elif condition.operator == '!=':
                if field_value != condition.value:
                    filtered.append(factor)
            elif condition.operator == 'in':
                if field_value in condition.value:
                    filtered.append(factor)
            elif condition.operator == 'not in':
                if field_value not in condition.value:
                    filtered.append(factor)
        
        return filtered
    
    def _normalize_score(self, series: pd.Series, value: float) -> float:
        """标准化得分到0-1范围"""
        if series.empty:
            return 0.0
        
        min_val = series.min()
        max_val = series.max()
        
        if max_val == min_val:
            return 0.5
        
        return (value - min_val) / (max_val - min_val)
    
    def _generate_recommendation(self, comparison: Dict) -> str:
        """生成推荐建议"""
        # 基于比较结果生成具体的投资建议
        # 简化实现
        
        factor1_better_count = 0
        factor2_better_count = 0
        
        for metric, result in comparison.items():
            if metric in ['comprehensive_score', 'predictiveness_score', 
                         'stability_score', 'monotonicity_score']:
                if result['better_factor'] == 'factor1':
                    factor1_better_count += 1
                else:
                    factor2_better_count += 1
        
        if factor1_better_count > factor2_better_count:
            return "建议优先使用因子1"
        elif factor1_better_count < factor2_better_count:
            return "建议优先使用因子2"
        else:
            return "两个因子各有优劣，建议根据具体需求选择"

# 全局实例
factor_ranking_system = FactorRankingSystem()