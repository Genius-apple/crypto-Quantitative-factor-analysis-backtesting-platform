"""
数据加载模块 - 负责高效读取和缓存feather格式数据
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Union
import logging
from datetime import datetime
import warnings
import os
import sys

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    from config import settings, get_data_file_path
except ImportError:
    # 如果直接导入失败，尝试相对导入
    from ..config import settings, get_data_file_path

logger = logging.getLogger(__name__)

class DataLoader:
    """数据加载器 - 支持多时间周期、多币种的数据加载"""
    
    def __init__(self, cache_enabled: bool = True):
        self.cache_enabled = cache_enabled
        self._cache: Dict[str, pd.DataFrame] = {}
        
    def load_single_asset(self, symbol: str, timeframe: str, 
                         start_date: Optional[str] = None,
                         end_date: Optional[str] = None) -> pd.DataFrame:
        """
        加载单个资产的数据
        
        Args:
            symbol: 交易对符号 (如: BTC_USDT)
            timeframe: 时间周期 (如: 1d, 1h)
            start_date: 开始日期 (YYYY-MM-DD)
            end_date: 结束日期 (YYYY-MM-DD)
            
        Returns:
            pd.DataFrame: 包含OHLCV数据的时间序列
        """
        cache_key = f"{symbol}_{timeframe}"
        
        # 检查缓存
        if self.cache_enabled and cache_key in self._cache:
            df = self._cache[cache_key]
            logger.info(f"从缓存加载数据: {symbol} {timeframe}")
        else:
            # 加载数据
            file_path = get_data_file_path(symbol, timeframe)
            if not file_path.exists():
                raise FileNotFoundError(f"数据文件不存在: {file_path}")
                
            try:
                df = pd.read_feather(file_path)
                # 确保时间索引
                if 'timestamp' in df.columns:
                    df['timestamp'] = pd.to_datetime(df['timestamp'])
                    df.set_index('timestamp', inplace=True)
                
                # 缓存数据
                if self.cache_enabled:
                    self._cache[cache_key] = df
                    
                logger.info(f"成功加载数据: {symbol} {timeframe}, 数据量: {len(df)}")
                
            except Exception as e:
                logger.error(f"加载数据失败: {file_path}, 错误: {e}")
                raise
        
        # 时间范围过滤
        if start_date or end_date:
            df = self._filter_by_date(df, start_date, end_date)
            
        return df
    
    def load_multiple_assets(self, symbols: List[str], timeframe: str,
                           start_date: Optional[str] = None,
                           end_date: Optional[str] = None) -> Dict[str, pd.DataFrame]:
        """
        加载多个资产的数据
        
        Args:
            symbols: 交易对符号列表
            timeframe: 时间周期
            start_date: 开始日期
            end_date: 结束日期
            
        Returns:
            Dict[str, pd.DataFrame]: 资产数据字典
        """
        data_dict = {}
        
        for symbol in symbols:
            try:
                df = self.load_single_asset(symbol, timeframe, start_date, end_date)
                data_dict[symbol] = df
            except Exception as e:
                logger.warning(f"加载资产 {symbol} 失败: {e}")
                continue
                
        return data_dict
    
    def load_universe_data(self, timeframe: str,
                          start_date: Optional[str] = None,
                          end_date: Optional[str] = None) -> Dict[str, pd.DataFrame]:
        """
        加载全市场数据
        
        Args:
            timeframe: 时间周期
            start_date: 开始日期
            end_date: 结束日期
            
        Returns:
            Dict[str, pd.DataFrame]: 全市场数据字典
        """
        return self.load_multiple_assets(settings.SUPPORTED_SYMBOLS, timeframe, start_date, end_date)
    
    def _filter_by_date(self, df: pd.DataFrame, 
                       start_date: Optional[str], 
                       end_date: Optional[str]) -> pd.DataFrame:
        """按日期范围过滤数据"""
        if start_date:
            start_dt = pd.to_datetime(start_date)
            df = df[df.index >= start_dt]
            
        if end_date:
            end_dt = pd.to_datetime(end_date)
            df = df[df.index <= end_dt]
            
        return df
    
    def clear_cache(self):
        """清空缓存"""
        self._cache.clear()
        logger.info("数据缓存已清空")
    
    def get_available_data_info(self) -> Dict[str, List[str]]:
        """获取可用的数据信息"""
        info = {}
        
        for symbol in settings.SUPPORTED_SYMBOLS:
            available_timeframes = []
            for timeframe in settings.SUPPORTED_TIMEFRAMES:
                file_path = get_data_file_path(symbol, timeframe)
                if file_path.exists():
                    available_timeframes.append(timeframe)
            
            if available_timeframes:
                info[symbol] = available_timeframes
                
        return info

# 全局数据加载器实例
data_loader = DataLoader()