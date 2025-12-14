"""
公式构建模块 - 支持用户自定义因子公式
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Callable, Union
import re
import ast
import logging
from .base import Factor, factor_factory

logger = logging.getLogger(__name__)

class FormulaParser:
    """公式解析器 - 解析用户自定义的因子公式"""
    
    def __init__(self):
        self._builtin_functions = self._init_builtin_functions()
    
    def parse_formula(self, formula: str, factor_name: str) -> Callable:
        """
        解析因子公式
        
        Args:
            formula: 因子公式字符串
            factor_name: 因子名称
            
        Returns:
            Callable: 可执行的因子计算函数
        """
        try:
            # 预处理公式
            formula = self._preprocess_formula(formula)
            
            # 解析公式
            parsed_expr = self._parse_expression(formula)
            
            # 创建计算函数
            def calculate_factor(data: pd.DataFrame) -> pd.Series:
                return self._evaluate_expression(parsed_expr, data)
            
            return calculate_factor
            
        except Exception as e:
            logger.error(f"解析公式失败: {formula}, 错误: {e}")
            raise
    
    def _preprocess_formula(self, formula: str) -> str:
        """预处理公式"""
        # 移除多余空格
        formula = re.sub(r'\s+', ' ', formula.strip())
        
        # 标准化函数调用
        formula = re.sub(r'(\w+)\s*\(', r'\1(', formula)
        
        return formula
    
    def _parse_expression(self, formula: str) -> ast.Expression:
        """解析表达式"""
        try:
            # 将公式包装为lambda函数
            lambda_expr = f"lambda data: {formula}"
            return ast.parse(lambda_expr, mode='eval')
        except SyntaxError as e:
            raise ValueError(f"公式语法错误: {e}")
    
    def _evaluate_expression(self, parsed_expr: ast.Expression, data: pd.DataFrame) -> pd.Series:
        """计算表达式"""
        # 创建安全的执行环境
        safe_globals = {
            'pd': pd,
            'np': np,
            'data': data,
            # 数据访问函数
            'open': data['open'],
            'high': data['high'],
            'low': data['low'],
            'close': data['close'],
            'volume': data['volume']
        }
        safe_globals.update(self._builtin_functions)
        
        # 执行表达式
        compiled_expr = compile(parsed_expr, '<string>', 'eval')
        lambda_func = eval(compiled_expr, safe_globals)
        
        # 调用lambda函数并传入data参数
        result = lambda_func(data)
        
        # 确保返回的是Series
        if isinstance(result, pd.Series):
            return result
        elif isinstance(result, (int, float)):
            return pd.Series([result] * len(data), index=data.index)
        else:
            raise ValueError("公式必须返回数值或Series")
    
    def _init_builtin_functions(self) -> Dict[str, Callable]:
        """初始化内置函数"""
        return {
            # 数学函数
            'abs': abs, 'round': round, 'min': min, 'max': max, 'sum': sum,
            'sqrt': np.sqrt, 'log': np.log, 'log10': np.log10, 'exp': np.exp,
            'sin': np.sin, 'cos': np.cos, 'tan': np.tan,
            
            # 统计函数
            'mean': np.mean, 'std': np.std, 'var': np.var, 'median': np.median,
            'quantile': np.quantile, 'corr': lambda x, y: x.corr(y),
            
            # 时间序列函数
            'shift': lambda x, n: x.shift(n),
            'rolling_mean': lambda x, w: x.rolling(w).mean(),
            'rolling_std': lambda x, w: x.rolling(w).std(),
            'rolling_max': lambda x, w: x.rolling(w).max(),
            'rolling_min': lambda x, w: x.rolling(w).min(),
            'ewm_mean': lambda x, s: x.ewm(span=s).mean(),
            
            # 技术指标函数
            'pct_change': lambda x, p: x.pct_change(p),
            'returns': lambda x: x.pct_change(),
            'volatility': lambda x, w: x.pct_change().rolling(w).std(),
            'momentum': lambda x, w: x / x.shift(w) - 1,
        }

class FormulaFactor(Factor):
    """公式因子 - 基于用户自定义公式的因子"""
    
    def __init__(self, name: str, formula: str, description: str = "", 
                 parameters: Optional[Dict] = None):
        super().__init__(name, description, "formula", parameters)
        self.formula = formula
        self.parser = FormulaParser()
        self.calculate_func = self.parser.parse_formula(formula, name)
    
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """计算因子值"""
        if not self.validate_data(data):
            return pd.Series(index=data.index)
        
        try:
            return self.calculate_func(data)
        except Exception as e:
            logger.error(f"计算公式因子 {self.name} 失败: {e}")
            return pd.Series(index=data.index)
    
    def get_required_columns(self) -> List[str]:
        """分析公式所需的列"""
        # 简单的列名提取（实际实现需要更复杂的解析）
        required_columns = []
        
        # 检查常见的列名
        common_columns = ['open', 'high', 'low', 'close', 'volume']
        for col in common_columns:
            if col in self.formula.lower():
                required_columns.append(col)
        
        return required_columns if required_columns else ['close']

class FactorCombiner:
    """因子组合器 - 支持多因子组合"""
    
    def __init__(self):
        self.combination_methods = {
            'equal_weight': self._equal_weight_combination,
            'ic_weight': self._ic_weight_combination,
            'mean_variance': self._mean_variance_combination,
            'hierarchical': self._hierarchical_combination,
        }
    
    def combine_factors(self, factors: Dict[str, pd.Series], 
                       method: str = 'equal_weight',
                       weights: Optional[Dict[str, float]] = None,
                       **kwargs) -> pd.Series:
        """
        组合多个因子
        
        Args:
            factors: 因子值字典
            method: 组合方法
            weights: 自定义权重
            
        Returns:
            pd.Series: 组合因子值
        """
        if method not in self.combination_methods:
            raise ValueError(f"不支持的组合方法: {method}")
        
        combination_func = self.combination_methods[method]
        return combination_func(factors, weights, **kwargs)
    
    def _equal_weight_combination(self, factors: Dict[str, pd.Series], 
                                 weights: Optional[Dict[str, float]], 
                                 **kwargs) -> pd.Series:
        """等权组合"""
        # 对齐数据索引
        aligned_factors = self._align_factors(factors)
        
        # 计算等权组合
        factor_matrix = pd.DataFrame(aligned_factors)
        equal_weights = pd.Series(1/len(factor_matrix.columns), index=factor_matrix.columns)
        
        combined_factor = factor_matrix.dot(equal_weights)
        
        return combined_factor
    
    def _ic_weight_combination(self, factors: Dict[str, pd.Series],
                              weights: Optional[Dict[str, float]],
                              ic_values: Dict[str, float], **kwargs) -> pd.Series:
        """IC加权组合"""
        # 对齐数据索引
        aligned_factors = self._align_factors(factors)
        
        # 计算IC权重
        if weights is None:
            # 基于IC值计算权重
            total_ic = sum(abs(ic) for ic in ic_values.values())
            if total_ic > 0:
                weights = {name: abs(ic) / total_ic for name, ic in ic_values.items()}
            else:
                weights = {name: 1/len(factors) for name in factors.keys()}
        
        # 应用权重
        factor_matrix = pd.DataFrame(aligned_factors)
        weight_series = pd.Series(weights)
        
        # 确保权重与因子对齐
        common_columns = factor_matrix.columns.intersection(weight_series.index)
        factor_matrix = factor_matrix[common_columns]
        weight_series = weight_series[common_columns]
        
        combined_factor = factor_matrix.dot(weight_series)
        
        return combined_factor
    
    def _mean_variance_combination(self, factors: Dict[str, pd.Series],
                                  weights: Optional[Dict[str, float]],
                                  **kwargs) -> pd.Series:
        """均值-方差优化组合"""
        # 对齐数据索引
        aligned_factors = self._align_factors(factors)
        factor_matrix = pd.DataFrame(aligned_factors)
        
        # 计算协方差矩阵
        cov_matrix = factor_matrix.cov()
        
        # 简单的最小方差组合（可扩展为更复杂的优化）
        try:
            # 使用伪逆处理奇异矩阵
            inv_cov = np.linalg.pinv(cov_matrix)
            ones = np.ones(len(cov_matrix))
            
            # 最小方差组合权重
            weights = inv_cov.dot(ones) / ones.dot(inv_cov).dot(ones)
            weight_series = pd.Series(weights, index=factor_matrix.columns)
            
            combined_factor = factor_matrix.dot(weight_series)
            
        except (np.linalg.LinAlgError, ValueError):
            # 回退到等权组合
            logger.warning("协方差矩阵奇异，回退到等权组合")
            combined_factor = self._equal_weight_combination(factors, weights, **kwargs)
        
        return combined_factor
    
    def _hierarchical_combination(self, factors: Dict[str, pd.Series],
                                 weights: Optional[Dict[str, float]],
                                 hierarchy: Dict[str, List[str]], **kwargs) -> pd.Series:
        """分层组合"""
        # 对齐数据索引
        aligned_factors = self._align_factors(factors)
        
        # 分层组合逻辑
        combined_factors = {}
        
        for group_name, factor_names in hierarchy.items():
            group_factors = {name: aligned_factors[name] for name in factor_names 
                           if name in aligned_factors}
            
            if group_factors:
                # 组内等权组合
                group_factor = self._equal_weight_combination(group_factors, None)
                combined_factors[group_name] = group_factor
        
        # 组间等权组合
        final_factor = self._equal_weight_combination(combined_factors, None)
        
        return final_factor
    
    def _align_factors(self, factors: Dict[str, pd.Series]) -> Dict[str, pd.Series]:
        """对齐因子数据"""
        # 找到共同的时间索引
        common_index = None
        for factor_series in factors.values():
            if common_index is None:
                common_index = factor_series.index
            else:
                common_index = common_index.intersection(factor_series.index)
        
        # 对齐数据
        aligned_factors = {}
        for name, factor_series in factors.items():
            aligned_factors[name] = factor_series.reindex(common_index)
        
        return aligned_factors

# 全局实例
formula_parser = FormulaParser()
factor_combiner = FactorCombiner()

# 注册公式因子到工厂
factor_factory.register_factor(FormulaFactor, "FORMULA", description="自定义公式因子")