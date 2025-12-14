"""
因子评分系统 - 实现因子综合评分算法
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any
import logging
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)

class FactorDimension(Enum):
    """因子评估维度"""
    PREDICTIVENESS = "predictiveness"  # 预测能力
    STABILITY = "stability"           # 稳定性
    MONOTONICITY = "monotonicity"     # 单调性
    DIVERSIFICATION = "diversification"  # 分散性
    ROBUSTNESS = "robustness"         # 稳健性

@dataclass
class ScoringWeights:
    """评分权重配置"""
    predictiveness: float = 0.4
    stability: float = 0.2
    monotonicity: float = 0.15
    diversification: float = 0.15
    robustness: float = 0.1

class FactorScoringSystem:
    """因子评分系统"""
    
    def __init__(self, weights: ScoringWeights = None):
        self.weights = weights or ScoringWeights()
        self._validate_weights()
    
    def _validate_weights(self):
        """验证权重配置"""
        total = sum([
            self.weights.predictiveness,
            self.weights.stability,
            self.weights.monotonicity,
            self.weights.diversification,
            self.weights.robustness
        ])
        
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"权重总和必须为1.0，当前为{total}")
    
    def calculate_comprehensive_score(self, evaluation_results: Dict) -> Dict[str, Any]:
        """
        计算因子综合评分
        
        Args:
            evaluation_results: 因子评估结果
            
        Returns:
            Dict[str, Any]: 评分结果
        """
        try:
            # 计算各维度得分
            dimension_scores = {}
            
            # 预测能力维度
            predictiveness_score = self._calculate_predictiveness_score(evaluation_results)
            dimension_scores[FactorDimension.PREDICTIVENESS.value] = predictiveness_score
            
            # 稳定性维度
            stability_score = self._calculate_stability_score(evaluation_results)
            dimension_scores[FactorDimension.STABILITY.value] = stability_score
            
            # 单调性维度
            monotonicity_score = self._calculate_monotonicity_score(evaluation_results)
            dimension_scores[FactorDimension.MONOTONICITY.value] = monotonicity_score
            
            # 分散性维度
            diversification_score = self._calculate_diversification_score(evaluation_results)
            dimension_scores[FactorDimension.DIVERSIFICATION.value] = diversification_score
            
            # 稳健性维度
            robustness_score = self._calculate_robustness_score(evaluation_results)
            dimension_scores[FactorDimension.ROBUSTNESS.value] = robustness_score
            
            # 计算综合得分
            comprehensive_score = (
                predictiveness_score * self.weights.predictiveness +
                stability_score * self.weights.stability +
                monotonicity_score * self.weights.monotonicity +
                diversification_score * self.weights.diversification +
                robustness_score * self.weights.robustness
            )
            
            # 评分等级
            score_grade = self._get_score_grade(comprehensive_score)
            
            return {
                'comprehensive_score': comprehensive_score,
                'score_grade': score_grade,
                'dimension_scores': dimension_scores,
                'weights': {
                    'predictiveness': self.weights.predictiveness,
                    'stability': self.weights.stability,
                    'monotonicity': self.weights.monotonicity,
                    'diversification': self.weights.diversification,
                    'robustness': self.weights.robustness
                },
                'interpretation': self._get_score_interpretation(comprehensive_score)
            }
            
        except Exception as e:
            logger.error(f"计算因子评分失败: {e}")
            raise
    
    def _calculate_predictiveness_score(self, evaluation_results: Dict) -> float:
        """计算预测能力得分"""
        ic_analysis = evaluation_results.get('ic_analysis', {})
        ic_stats = ic_analysis.get('ic_statistics', {})
        
        # 关键指标
        ic_mean = abs(ic_stats.get('ic_mean', 0))
        ic_ir = ic_stats.get('ic_ir', 0)
        ic_positive_ratio = ic_stats.get('ic_positive_ratio', 0)
        
        # 标准化得分 (0-1范围)
        ic_mean_score = min(ic_mean * 10, 1.0)  # IC均值越大越好
        ic_ir_score = min(abs(ic_ir) * 2, 1.0)  # ICIR绝对值越大越好
        ic_positive_score = min(abs(ic_positive_ratio - 0.5) * 2, 1.0)  # 偏离0.5越多越好
        
        # 综合预测能力得分
        predictiveness_score = (ic_mean_score * 0.4 + 
                              ic_ir_score * 0.4 + 
                              ic_positive_score * 0.2)
        
        return max(0.0, min(1.0, predictiveness_score))
    
    def _calculate_stability_score(self, evaluation_results: Dict) -> float:
        """计算稳定性得分"""
        stability_test = evaluation_results.get('stability_test', {})
        
        # 关键指标
        stability_ratio = stability_test.get('stability_ratio', 0)
        max_drawdown = stability_test.get('max_drawdown', 0)
        consistency_score = stability_test.get('consistency_score', 0)
        
        # 标准化得分
        stability_ratio_score = stability_ratio  # 稳定性比率越高越好
        max_drawdown_score = 1.0 - min(max_drawdown, 1.0)  # 最大回撤越小越好
        consistency_score_norm = consistency_score  # 一致性得分越高越好
        
        # 综合稳定性得分
        stability_score = (stability_ratio_score * 0.4 + 
                         max_drawdown_score * 0.3 + 
                         consistency_score_norm * 0.3)
        
        return max(0.0, min(1.0, stability_score))
    
    def _calculate_monotonicity_score(self, evaluation_results: Dict) -> float:
        """计算单调性得分"""
        monotonicity_test = evaluation_results.get('monotonicity_test', {})
        
        # 关键指标
        monotonicity_score = monotonicity_test.get('monotonicity_score', 0)
        monotonic_positive_ratio = monotonicity_test.get('monotonic_positive_ratio', 0)
        
        # 标准化得分
        monotonicity_score_norm = monotonicity_score
        monotonic_ratio_score = min(monotonic_positive_ratio * 2, 1.0)
        
        # 综合单调性得分
        monotonicity_total_score = (monotonicity_score_norm * 0.6 + 
                                  monotonic_ratio_score * 0.4)
        
        return max(0.0, min(1.0, monotonicity_total_score))
    
    def _calculate_diversification_score(self, evaluation_results: Dict) -> float:
        """计算分散性得分"""
        # 这里可以基于因子与其他因子的相关性来计算分散性
        # 简化实现，使用IC序列的变异系数
        ic_analysis = evaluation_results.get('ic_analysis', {})
        ic_series = ic_analysis.get('ic_series', pd.Series())
        
        if len(ic_series) > 0:
            # 计算IC序列的变异系数
            ic_std = ic_series.std()
            ic_mean = ic_series.mean()
            
            if abs(ic_mean) > 1e-6:
                cv = abs(ic_std / ic_mean)
                # 变异系数越小，分散性越好
                diversification_score = 1.0 - min(cv, 1.0)
            else:
                diversification_score = 0.5
        else:
            diversification_score = 0.0
        
        return max(0.0, min(1.0, diversification_score))
    
    def _calculate_robustness_score(self, evaluation_results: Dict) -> float:
        """计算稳健性得分"""
        # 稳健性可以通过在不同时间段的表现稳定性来衡量
        # 简化实现，使用显著性检验结果
        significance_test = evaluation_results.get('significance_test', {})
        
        is_significant = significance_test.get('is_significant', False)
        p_value = significance_test.get('p_value', 1.0)
        
        # 显著性检验得分
        significance_score = 1.0 if is_significant else 0.0
        
        # p值得分 (p值越小越好)
        p_value_score = 1.0 - min(p_value, 1.0)
        
        # 综合稳健性得分
        robustness_score = (significance_score * 0.6 + p_value_score * 0.4)
        
        return max(0.0, min(1.0, robustness_score))
    
    def _get_score_grade(self, score: float) -> str:
        """获取评分等级"""
        if score >= 0.9:
            return "A+"
        elif score >= 0.8:
            return "A"
        elif score >= 0.7:
            return "B+"
        elif score >= 0.6:
            return "B"
        elif score >= 0.5:
            return "C+"
        elif score >= 0.4:
            return "C"
        elif score >= 0.3:
            return "D"
        else:
            return "F"
    
    def _get_score_interpretation(self, score: float) -> str:
        """获取评分解释"""
        if score >= 0.8:
            return "优秀因子，具有很好的预测能力和稳定性"
        elif score >= 0.7:
            return "良好因子，具有较好的投资价值"
        elif score >= 0.6:
            return "一般因子，需要进一步优化"
        elif score >= 0.5:
            return "较差因子，投资价值有限"
        else:
            return "无效因子，不建议使用"
    
    def score_multiple_factors(self, factors_evaluations: Dict[str, Dict]) -> pd.DataFrame:
        """
        批量评分多个因子
        
        Args:
            factors_evaluations: 因子名称到评估结果的映射
            
        Returns:
            pd.DataFrame: 评分结果表格
        """
        scoring_results = []
        
        for factor_name, evaluation_results in factors_evaluations.items():
            try:
                score_result = self.calculate_comprehensive_score(evaluation_results)
                
                scoring_results.append({
                    'factor_name': factor_name,
                    'comprehensive_score': score_result['comprehensive_score'],
                    'score_grade': score_result['score_grade'],
                    'predictiveness_score': score_result['dimension_scores']['predictiveness'],
                    'stability_score': score_result['dimension_scores']['stability'],
                    'monotonicity_score': score_result['dimension_scores']['monotonicity'],
                    'diversification_score': score_result['dimension_scores']['diversification'],
                    'robustness_score': score_result['dimension_scores']['robustness']
                })
                
            except Exception as e:
                logger.warning(f"评分因子 {factor_name} 失败: {e}")
        
        return pd.DataFrame(scoring_results)
    
    def update_scoring_weights(self, new_weights: ScoringWeights):
        """更新评分权重"""
        self.weights = new_weights
        self._validate_weights()
        logger.info("评分权重已更新")
    
    def get_scoring_summary(self, factors_evaluations: Dict[str, Dict]) -> Dict:
        """获取评分摘要"""
        scoring_df = self.score_multiple_factors(factors_evaluations)
        
        if len(scoring_df) == 0:
            return {}
        
        return {
            'total_factors': len(scoring_df),
            'average_score': scoring_df['comprehensive_score'].mean(),
            'best_factor': scoring_df.loc[scoring_df['comprehensive_score'].idxmax(), 'factor_name'],
            'worst_factor': scoring_df.loc[scoring_df['comprehensive_score'].idxmin(), 'factor_name'],
            'score_distribution': {
                'A+': len(scoring_df[scoring_df['score_grade'] == 'A+']),
                'A': len(scoring_df[scoring_df['score_grade'] == 'A']),
                'B+': len(scoring_df[scoring_df['score_grade'] == 'B+']),
                'B': len(scoring_df[scoring_df['score_grade'] == 'B']),
                'C+': len(scoring_df[scoring_df['score_grade'] == 'C+']),
                'C': len(scoring_df[scoring_df['score_grade'] == 'C']),
                'D': len(scoring_df[scoring_df['score_grade'] == 'D']),
                'F': len(scoring_df[scoring_df['score_grade'] == 'F'])
            }
        }

# 全局实例
factor_scoring_system = FactorScoringSystem()