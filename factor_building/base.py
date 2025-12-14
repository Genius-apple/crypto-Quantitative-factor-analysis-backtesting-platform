"""
因子构建基础模块 - 定义因子基类和接口
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Union, Any
import pandas as pd
import numpy as np
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class Factor(ABC):
    """因子基类"""
    
    def __init__(self, name: str, description: str = "", 
                 category: str = "technical", 
                 parameters: Optional[Dict[str, Any]] = None):
        self.name = name
        self.description = description
        self.category = category
        self.parameters = parameters or {}
        self._data = None
    
    @abstractmethod
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """
        计算因子值
        
        Args:
            data: 输入数据
            
        Returns:
            pd.Series: 因子值序列
        """
        pass
    
    def validate_data(self, data: pd.DataFrame) -> bool:
        """验证输入数据"""
        required_columns = self.get_required_columns()
        missing_columns = [col for col in required_columns if col not in data.columns]
        
        if missing_columns:
            logger.error(f"因子 {self.name} 缺少必要列: {missing_columns}")
            return False
        
        if len(data) < self.get_min_data_length():
            logger.error(f"数据长度不足: {len(data)} < {self.get_min_data_length()}")
            return False
            
        return True
    
    @abstractmethod
    def get_required_columns(self) -> List[str]:
        """获取因子计算所需的列"""
        pass
    
    def get_min_data_length(self) -> int:
        """获取最小数据长度"""
        return 20
    
    def __call__(self, data: pd.DataFrame) -> pd.Series:
        """使因子可调用"""
        return self.calculate(data)
    
    def __repr__(self) -> str:
        return f"Factor(name='{self.name}', category='{self.category}')"

class TechnicalFactor(Factor):
    """技术指标因子基类"""
    
    def __init__(self, name: str, description: str = "", parameters: Optional[Dict] = None):
        super().__init__(name, description, "technical", parameters)
    
    def get_required_columns(self) -> List[str]:
        return ['open', 'high', 'low', 'close', 'volume']

class FundamentalFactor(Factor):
    """基本面因子基类"""
    
    def __init__(self, name: str, description: str = "", parameters: Optional[Dict] = None):
        super().__init__(name, description, "fundamental", parameters)
    
    def get_required_columns(self) -> List[str]:
        return ['close', 'volume']

class MacroFactor(Factor):
    """宏观因子基类"""
    
    def __init__(self, name: str, description: str = "", parameters: Optional[Dict] = None):
        super().__init__(name, description, "macro", parameters)
    
    def get_required_columns(self) -> List[str]:
        return ['close']

class FactorFactory:
    """因子工厂 - 负责创建和管理因子实例"""
    
    def __init__(self):
        self._factors = {}
        self._register_builtin_factors()
    
    def register_factor(self, factor_class, name: str, **kwargs):
        """注册因子类"""
        self._factors[name] = (factor_class, kwargs)
    
    def create_factor(self, name: str, **parameters) -> Factor:
        """创建因子实例"""
        if name not in self._factors:
            raise ValueError(f"未知因子: {name}")
        
        factor_class, default_params = self._factors[name]
        
        # 合并参数
        final_params = default_params.copy()
        final_params.update(parameters)
        
        return factor_class(name=name, **final_params)
    
    def list_factors(self) -> List[str]:
        """列出所有可用因子"""
        return list(self._factors.keys())
    
    def _register_builtin_factors(self):
        """注册内置因子"""
        # 技术指标因子
        self.register_factor(MovingAverageFactor, "MA", description="移动平均线因子")
        self.register_factor(RSIFactor, "RSI", description="相对强弱指数")
        self.register_factor(MACDFactor, "MACD", description="移动平均收敛散度")
        self.register_factor(BollingerBandsFactor, "BB", description="布林带因子")
        self.register_factor(VolumeFactor, "VOL", description="成交量因子")
        
        # 动量因子
        self.register_factor(MomentumFactor, "MOM", description="动量因子")
        self.register_factor(ReturnFactor, "RET", description="收益率因子")
        
        # 波动率因子
        self.register_factor(VolatilityFactor, "VOLATILITY", description="波动率因子")

# 具体因子实现
class MovingAverageFactor(TechnicalFactor):
    """移动平均线因子"""
    
    def __init__(self, name: str = "MA", window: int = 20, ma_type: str = "sma"):
        super().__init__(name, f"{window}期{ma_type.upper()}移动平均线")
        self.window = window
        self.ma_type = ma_type
        self.parameters = {"window": window, "ma_type": ma_type}
    
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        if not self.validate_data(data):
            return pd.Series(index=data.index)
        
        close = data['close']
        
        if self.ma_type == "sma":
            # 简单移动平均
            ma = close.rolling(window=self.window).mean()
        elif self.ma_type == "ema":
            # 指数移动平均
            ma = close.ewm(span=self.window).mean()
        elif self.ma_type == "wma":
            # 加权移动平均
            weights = np.arange(1, self.window + 1)
            ma = close.rolling(window=self.window).apply(
                lambda x: np.average(x, weights=weights), raw=True
            )
        else:
            raise ValueError(f"不支持的移动平均类型: {self.ma_type}")
        
        # 计算价格与移动平均的偏离度
        factor_values = (close - ma) / ma
        
        return factor_values

class RSIFactor(TechnicalFactor):
    """RSI因子"""
    
    def __init__(self, name: str = "RSI", window: int = 14):
        super().__init__(name, f"{window}期相对强弱指数")
        self.window = window
        self.parameters = {"window": window}
    
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        if not self.validate_data(data):
            return pd.Series(index=data.index)
        
        close = data['close']
        
        # 计算价格变化
        delta = close.diff()
        
        # 计算上涨和下跌
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        
        # 计算平均增益和平均损失
        avg_gain = gain.rolling(window=self.window).mean()
        avg_loss = loss.rolling(window=self.window).mean()
        
        # 计算RSI
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        
        # 标准化到[-1, 1]范围
        factor_values = (rsi - 50) / 50
        
        return factor_values

class MACDFactor(TechnicalFactor):
    """MACD因子"""
    
    def __init__(self, name: str = "MACD", fast: int = 12, slow: int = 26, signal: int = 9):
        super().__init__(name, f"MACD指标(fast={fast}, slow={slow}, signal={signal})")
        self.fast = fast
        self.slow = slow
        self.signal = signal
        self.parameters = {"fast": fast, "slow": slow, "signal": signal}
    
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        if not self.validate_data(data):
            return pd.Series(index=data.index)
        
        close = data['close']
        
        # 计算EMA
        ema_fast = close.ewm(span=self.fast).mean()
        ema_slow = close.ewm(span=self.slow).mean()
        
        # 计算MACD线
        macd_line = ema_fast - ema_slow
        
        # 计算信号线
        signal_line = macd_line.ewm(span=self.signal).mean()
        
        # 计算MACD柱状图
        macd_histogram = macd_line - signal_line
        
        # 使用MACD柱状图作为因子值
        factor_values = macd_histogram
        
        return factor_values

class BollingerBandsFactor(TechnicalFactor):
    """布林带因子"""
    
    def __init__(self, name: str = "BB", window: int = 20, num_std: float = 2.0):
        super().__init__(name, f"{window}期布林带(num_std={num_std})")
        self.window = window
        self.num_std = num_std
        self.parameters = {"window": window, "num_std": num_std}
    
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        if not self.validate_data(data):
            return pd.Series(index=data.index)
        
        close = data['close']
        
        # 计算中轨（移动平均）
        middle_band = close.rolling(window=self.window).mean()
        
        # 计算标准差
        std = close.rolling(window=self.window).std()
        
        # 计算上下轨
        upper_band = middle_band + (std * self.num_std)
        lower_band = middle_band - (std * self.num_std)
        
        # 计算布林带百分比
        bb_percent = (close - lower_band) / (upper_band - lower_band)
        
        # 标准化到[-1, 1]范围
        factor_values = (bb_percent - 0.5) * 2
        
        return factor_values

class VolumeFactor(TechnicalFactor):
    """成交量因子"""
    
    def __init__(self, name: str = "VOL", window: int = 20):
        super().__init__(name, f"{window}期成交量因子")
        self.window = window
        self.parameters = {"window": window}
    
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        if not self.validate_data(data):
            return pd.Series(index=data.index)
        
        volume = data['volume']
        
        # 计算成交量移动平均
        volume_ma = volume.rolling(window=self.window).mean()
        
        # 计算成交量比率
        volume_ratio = volume / volume_ma
        
        # 对数变换以降低偏度
        factor_values = np.log(volume_ratio)
        
        return factor_values

class MomentumFactor(TechnicalFactor):
    """动量因子"""
    
    def __init__(self, name: str = "MOM", window: int = 10):
        super().__init__(name, f"{window}期动量因子")
        self.window = window
        self.parameters = {"window": window}
    
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        if not self.validate_data(data):
            return pd.Series(index=data.index)
        
        close = data['close']
        
        # 计算动量（当前价格与N期前价格之比）
        momentum = close / close.shift(self.window) - 1
        
        factor_values = momentum
        
        return factor_values

class ReturnFactor(FundamentalFactor):
    """收益率因子"""
    
    def __init__(self, name: str = "RET", window: int = 1):
        super().__init__(name, f"{window}期收益率因子")
        self.window = window
        self.parameters = {"window": window}
    
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        if not self.validate_data(data):
            return pd.Series(index=data.index)
        
        close = data['close']
        
        # 计算收益率
        returns = close.pct_change(periods=self.window)
        
        factor_values = returns
        
        return factor_values

class VolatilityFactor(FundamentalFactor):
    """波动率因子"""
    
    def __init__(self, name: str = "VOLATILITY", window: int = 20):
        super().__init__(name, f"{window}期波动率因子")
        self.window = window
        self.parameters = {"window": window}
    
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        if not self.validate_data(data):
            return pd.Series(index=data.index)
        
        close = data['close']
        
        # 计算收益率
        returns = close.pct_change()
        
        # 计算滚动波动率
        volatility = returns.rolling(window=self.window).std()
        
        factor_values = volatility
        
        return factor_values

# 全局因子工厂实例
factor_factory = FactorFactory()