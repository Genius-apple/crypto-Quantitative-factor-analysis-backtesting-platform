"""
数据清洗模块 - 负责数据质量控制和预处理
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
from scipy import stats
import warnings

logger = logging.getLogger(__name__)

class DataCleaner:
    """数据清洗器 - 处理缺失值、异常值、数据标准化等"""
    
    def __init__(self, z_score_threshold: float = 3.0, 
                 fill_method: str = "ffill",
                 min_required_data_ratio: float = 0.8):
        self.z_score_threshold = z_score_threshold
        self.fill_method = fill_method
        self.min_required_data_ratio = min_required_data_ratio
    
    def clean_ohlcv_data(self, df: pd.DataFrame, 
                        price_columns: List[str] = ['open', 'high', 'low', 'close'],
                        volume_column: str = 'volume') -> pd.DataFrame:
        """
        清洗OHLCV数据
        
        Args:
            df: 原始数据
            price_columns: 价格列名
            volume_column: 成交量列名
            
        Returns:
            pd.DataFrame: 清洗后的数据
        """
        df_clean = df.copy()
        
        # 1. 检查数据完整性
        self._check_data_integrity(df_clean)
        
        # 2. 处理缺失值
        df_clean = self._handle_missing_values(df_clean, price_columns, volume_column)
        
        # 3. 处理异常值
        df_clean = self._handle_outliers(df_clean, price_columns, volume_column)
        
        # 4. 数据验证
        df_clean = self._validate_data(df_clean, price_columns)
        
        # 5. 计算收益率
        df_clean = self._calculate_returns(df_clean)
        
        logger.info(f"数据清洗完成: 原始数据量 {len(df)}, 清洗后数据量 {len(df_clean)}")
        
        return df_clean
    
    def _check_data_integrity(self, df: pd.DataFrame):
        """检查数据完整性"""
        total_rows = len(df)
        
        # 检查缺失值比例
        missing_ratio = df.isnull().sum() / total_rows
        high_missing_columns = missing_ratio[missing_ratio > 0.3].index.tolist()
        
        if high_missing_columns:
            logger.warning(f"以下列缺失值比例超过30%: {high_missing_columns}")
        
        # 检查数据量是否足够
        if total_rows < 10:
            raise ValueError(f"数据量过少: {total_rows} 行")
    
    def _handle_missing_values(self, df: pd.DataFrame, 
                              price_columns: List[str], 
                              volume_column: str) -> pd.DataFrame:
        """处理缺失值"""
        df_clean = df.copy()
        
        # 价格数据使用前向填充
        for col in price_columns:
            if col in df_clean.columns:
                df_clean[col] = df_clean[col].fillna(method='ffill')
        
        # 成交量数据使用0填充
        if volume_column in df_clean.columns:
            df_clean[volume_column] = df_clean[volume_column].fillna(0)
        
        # 删除仍然存在缺失值的行
        df_clean = df_clean.dropna()
        
        return df_clean
    
    def _handle_outliers(self, df: pd.DataFrame, 
                        price_columns: List[str], 
                        volume_column: str) -> pd.DataFrame:
        """处理异常值"""
        df_clean = df.copy()
        
        # 价格数据异常值处理
        for col in price_columns:
            if col in df_clean.columns:
                # 使用Z-score检测异常值
                z_scores = np.abs(stats.zscore(df_clean[col]))
                outliers = z_scores > self.z_score_threshold
                
                if outliers.any():
                    logger.info(f"检测到 {col} 列异常值: {outliers.sum()} 个")
                    # 使用中位数替换异常值
                    median_val = df_clean[col].median()
                    df_clean.loc[outliers, col] = median_val
        
        # 成交量异常值处理
        if volume_column in df_clean.columns:
            # 成交量不能为负
            df_clean[volume_column] = df_clean[volume_column].clip(lower=0)
            
            # 处理极端大的成交量
            q99 = df_clean[volume_column].quantile(0.99)
            df_clean[volume_column] = df_clean[volume_column].clip(upper=q99)
        
        return df_clean
    
    def _validate_data(self, df: pd.DataFrame, price_columns: List[str]) -> pd.DataFrame:
        """数据验证"""
        df_clean = df.copy()
        
        # 检查价格数据的合理性
        for col in price_columns:
            if col in df_clean.columns:
                # 价格不能为负
                df_clean[col] = df_clean[col].clip(lower=0.0001)
                
                # 检查价格是否合理（避免极端值）
                if df_clean[col].max() / df_clean[col].median() > 1000:
                    logger.warning(f"{col} 列可能存在极端值")
        
        # 检查OHLC关系
        if all(col in df_clean.columns for col in ['open', 'high', 'low', 'close']):
            invalid_high = df_clean['high'] < df_clean[['open', 'close']].max(axis=1)
            invalid_low = df_clean['low'] > df_clean[['open', 'close']].min(axis=1)
            
            if invalid_high.any() or invalid_low.any():
                logger.warning("检测到OHLC数据关系异常")
                # 修正异常数据
                df_clean['high'] = df_clean[['open', 'close', 'high']].max(axis=1)
                df_clean['low'] = df_clean[['open', 'close', 'low']].min(axis=1)
        
        return df_clean
    
    def _calculate_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算收益率"""
        df_clean = df.copy()
        
        if 'close' in df_clean.columns:
            # 简单收益率
            df_clean['return'] = df_clean['close'].pct_change()
            
            # 对数收益率
            df_clean['log_return'] = np.log(df_clean['close'] / df_clean['close'].shift(1))
            
            # 填充第一个值的NaN
            df_clean['return'] = df_clean['return'].fillna(0)
            df_clean['log_return'] = df_clean['log_return'].fillna(0)
        
        return df_clean
    
    def standardize_data(self, df: pd.DataFrame, 
                        columns: List[str], 
                        method: str = "zscore") -> pd.DataFrame:
        """
        数据标准化
        
        Args:
            df: 原始数据
            columns: 需要标准化的列
            method: 标准化方法 (zscore, minmax, robust)
            
        Returns:
            pd.DataFrame: 标准化后的数据
        """
        df_std = df.copy()
        
        for col in columns:
            if col not in df_std.columns:
                continue
                
            if method == "zscore":
                # Z-score标准化
                mean_val = df_std[col].mean()
                std_val = df_std[col].std()
                if std_val > 0:
                    df_std[f"{col}_std"] = (df_std[col] - mean_val) / std_val
                else:
                    df_std[f"{col}_std"] = 0
                    
            elif method == "minmax":
                # Min-Max标准化
                min_val = df_std[col].min()
                max_val = df_std[col].max()
                if max_val > min_val:
                    df_std[f"{col}_std"] = (df_std[col] - min_val) / (max_val - min_val)
                else:
                    df_std[f"{col}_std"] = 0
                    
            elif method == "robust":
                # Robust标准化（使用中位数和IQR）
                median_val = df_std[col].median()
                q1 = df_std[col].quantile(0.25)
                q3 = df_std[col].quantile(0.75)
                iqr = q3 - q1
                if iqr > 0:
                    df_std[f"{col}_std"] = (df_std[col] - median_val) / iqr
                else:
                    df_std[f"{col}_std"] = 0
        
        return df_std

# 全局数据清洗器实例
data_cleaner = DataCleaner()