"""
投资组合管理模块 - 资产配置、权重计算、再平衡
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
import logging
from datetime import datetime
import warnings

logger = logging.getLogger(__name__)

class PortfolioManager:
    """投资组合管理器 - 管理投资组合的构建和再平衡"""
    
    def __init__(self, initial_capital: float = 1000000.0,
                 rebalance_frequency: str = "monthly",
                 max_assets: int = 50,
                 weight_method: str = "equal_weight"):
        self.initial_capital = initial_capital
        self.rebalance_frequency = rebalance_frequency
        self.max_assets = max_assets
        self.weight_method = weight_method
        self.current_portfolio = {}
        self.cash = initial_capital
        self.portfolio_value_history = []
        self.transaction_history = []
    
    def calculate_weights(self, factor_scores: pd.Series, 
                         method: str = None,
                         **kwargs) -> pd.Series:
        """
        计算资产权重
        
        Args:
            factor_scores: 因子得分序列
            method: 权重计算方法
            
        Returns:
            pd.Series: 资产权重
        """
        method = method or self.weight_method
        
        if method == "equal_weight":
            return self._equal_weight(factor_scores)
        elif method == "rank_weight":
            return self._rank_weight(factor_scores)
        elif method == "score_weight":
            return self._score_weight(factor_scores)
        elif method == "mean_variance":
            return self._mean_variance_weight(factor_scores, **kwargs)
        elif method == "risk_parity":
            return self._risk_parity_weight(factor_scores, **kwargs)
        else:
            raise ValueError(f"不支持的权重计算方法: {method}")
    
    def _equal_weight(self, factor_scores: pd.Series) -> pd.Series:
        """等权配置"""
        # 选择前N个资产
        selected_assets = factor_scores.nlargest(self.max_assets).index
        n_selected = len(selected_assets)
        
        if n_selected == 0:
            return pd.Series(dtype=float)
        
        weights = pd.Series(1.0 / n_selected, index=selected_assets)
        return weights
    
    def _rank_weight(self, factor_scores: pd.Series) -> pd.Series:
        """按排名加权"""
        # 选择前N个资产
        selected_assets = factor_scores.nlargest(self.max_assets).index
        n_selected = len(selected_assets)
        
        if n_selected == 0:
            return pd.Series(dtype=float)
        
        # 按排名分配权重（排名越高权重越大）
        ranks = pd.Series(range(n_selected, 0, -1), index=selected_assets)
        weights = ranks / ranks.sum()
        
        return weights
    
    def _score_weight(self, factor_scores: pd.Series) -> pd.Series:
        """按因子得分加权"""
        # 选择前N个资产
        selected_assets = factor_scores.nlargest(self.max_assets).index
        selected_scores = factor_scores[selected_assets]
        
        if len(selected_scores) == 0:
            return pd.Series(dtype=float)
        
        # 确保所有得分为正
        min_score = selected_scores.min()
        if min_score <= 0:
            selected_scores = selected_scores - min_score + 1e-6
        
        weights = selected_scores / selected_scores.sum()
        return weights
    
    def _mean_variance_weight(self, factor_scores: pd.Series,
                             returns_data: pd.DataFrame,
                             lookback_period: int = 252) -> pd.Series:
        """均值-方差优化权重"""
        # 选择前N个资产
        selected_assets = factor_scores.nlargest(self.max_assets).index
        
        if len(selected_assets) == 0:
            return pd.Series(dtype=float)
        
        # 获取历史收益率数据
        try:
            returns_subset = returns_data[selected_assets].iloc[-lookback_period:]
            
            # 计算协方差矩阵
            cov_matrix = returns_subset.cov()
            
            # 简单的最小方差组合
            try:
                inv_cov = np.linalg.pinv(cov_matrix)
                ones = np.ones(len(cov_matrix))
                
                weights = inv_cov.dot(ones) / ones.dot(inv_cov).dot(ones)
                weight_series = pd.Series(weights, index=selected_assets)
                
            except (np.linalg.LinAlgError, ValueError):
                # 回退到等权组合
                logger.warning("协方差矩阵奇异，回退到等权组合")
                weight_series = self._equal_weight(factor_scores)
            
            return weight_series
            
        except Exception as e:
            logger.warning(f"均值-方差优化失败: {e}")
            return self._equal_weight(factor_scores)
    
    def _risk_parity_weight(self, factor_scores: pd.Series,
                           volatility_data: pd.Series) -> pd.Series:
        """风险平价权重"""
        # 选择前N个资产
        selected_assets = factor_scores.nlargest(self.max_assets).index
        
        if len(selected_assets) == 0:
            return pd.Series(dtype=float)
        
        # 获取波动率数据
        try:
            volatilities = volatility_data[selected_assets]
            
            # 风险平价权重（与波动率成反比）
            risk_contributions = 1.0 / volatilities
            weights = risk_contributions / risk_contributions.sum()
            
            return weights
            
        except Exception as e:
            logger.warning(f"风险平价权重计算失败: {e}")
            return self._equal_weight(factor_scores)
    
    def rebalance_portfolio(self, target_weights: pd.Series,
                           current_prices: pd.Series,
                           transaction_cost: float = 0.001) -> Dict:
        """
        再平衡投资组合
        
        Args:
            target_weights: 目标权重
            current_prices: 当前价格
            transaction_cost: 交易成本率
            
        Returns:
            Dict: 交易结果
        """
        # 计算当前投资组合价值
        current_value = self._calculate_portfolio_value(current_prices)
        total_value = current_value + self.cash
        
        # 计算目标持仓金额
        target_values = target_weights * total_value
        
        # 计算当前持仓金额
        current_values = {}
        for asset, shares in self.current_portfolio.items():
            if asset in current_prices.index:
                current_values[asset] = shares * current_prices[asset]
        
        # 生成交易指令
        transactions = []
        total_transaction_cost = 0.0
        
        # 处理现有持仓
        for asset in set(list(current_values.keys()) + list(target_weights.index)):
            current_value = current_values.get(asset, 0.0)
            target_value = target_values.get(asset, 0.0)
            
            # 计算需要交易的金额
            trade_value = target_value - current_value
            
            if abs(trade_value) > 1e-6:  # 忽略微小差异
                # 计算交易股数
                price = current_prices.get(asset, 0.0)
                if price > 1e-6:
                    trade_shares = trade_value / price
                    
                    # 计算交易成本
                    transaction_cost_amount = abs(trade_value) * transaction_cost
                    total_transaction_cost += transaction_cost_amount
                    
                    # 记录交易
                    transactions.append({
                        'asset': asset,
                        'shares': trade_shares,
                        'value': trade_value,
                        'cost': transaction_cost_amount,
                        'timestamp': datetime.now()
                    })
        
        # 执行交易（简化实现）
        for transaction in transactions:
            asset = transaction['asset']
            shares = transaction['shares']
            cost = transaction['cost']
            
            # 更新持仓
            if asset not in self.current_portfolio:
                self.current_portfolio[asset] = 0.0
            
            self.current_portfolio[asset] += shares
            self.cash -= shares * current_prices[asset] - cost
            
            # 清理零持仓
            if abs(self.current_portfolio[asset]) < 1e-6:
                del self.current_portfolio[asset]
        
        # 记录交易历史
        self.transaction_history.extend(transactions)
        
        return {
            'transactions': transactions,
            'total_cost': total_transaction_cost,
            'new_cash': self.cash
        }
    
    def _calculate_portfolio_value(self, current_prices: pd.Series) -> float:
        """计算投资组合当前价值"""
        total_value = 0.0
        
        for asset, shares in self.current_portfolio.items():
            if asset in current_prices.index:
                total_value += shares * current_prices[asset]
        
        return total_value
    
    def update_portfolio_value(self, current_prices: pd.Series, 
                             timestamp: datetime) -> float:
        """更新投资组合价值"""
        portfolio_value = self._calculate_portfolio_value(current_prices)
        total_value = portfolio_value + self.cash
        
        self.portfolio_value_history.append({
            'timestamp': timestamp,
            'portfolio_value': portfolio_value,
            'cash': self.cash,
            'total_value': total_value
        })
        
        return total_value

class PositionSizer:
    """头寸规模计算器 - 计算合适的头寸规模"""
    
    def __init__(self, max_position_size: float = 0.1,
                 volatility_target: float = 0.15,
                 risk_per_trade: float = 0.02):
        self.max_position_size = max_position_size
        self.volatility_target = volatility_target
        self.risk_per_trade = risk_per_trade
    
    def calculate_position_size(self, portfolio_value: float,
                               asset_volatility: float,
                               confidence_score: float = 1.0) -> float:
        """
        计算头寸规模
        
        Args:
            portfolio_value: 投资组合价值
            asset_volatility: 资产波动率
            confidence_score: 置信度得分 (0-1)
            
        Returns:
            float: 头寸规模（占组合价值的比例）
        """
        # 基于波动率的目标头寸
        if asset_volatility > 0:
            volatility_based_size = self.volatility_target / asset_volatility
        else:
            volatility_based_size = self.max_position_size
        
        # 基于风险的头寸
        risk_based_size = self.risk_per_trade * confidence_score
        
        # 取较小值
        position_size = min(volatility_based_size, risk_based_size, self.max_position_size)
        
        # 确保为正数
        position_size = max(0, position_size)
        
        return position_size
    
    def calculate_volatility(self, returns_series: pd.Series, 
                           lookback_period: int = 252) -> float:
        """计算波动率"""
        if len(returns_series) < lookback_period:
            lookback_period = len(returns_series)
        
        recent_returns = returns_series.tail(lookback_period)
        
        if len(recent_returns) == 0:
            return 0.0
        
        # 年化波动率
        daily_volatility = recent_returns.std()
        annualized_volatility = daily_volatility * np.sqrt(252)
        
        return annualized_volatility

# 全局实例
portfolio_manager = PortfolioManager()
position_sizer = PositionSizer()