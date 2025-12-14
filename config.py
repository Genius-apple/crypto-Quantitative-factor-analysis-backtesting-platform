"""
系统配置模块 - 集中管理所有配置参数
"""

from pathlib import Path
from typing import Dict, List, Optional

try:
    from pydantic_settings import BaseSettings
    from pydantic import Field
except ImportError:
    # 兼容旧版本pydantic
    from pydantic import BaseSettings, Field

class Settings(BaseSettings):
    """系统配置"""
    
    # 路径配置
    DATA_DIR: Path = Path("data")
    RESULTS_DIR: Path = Path("results")
    LOGS_DIR: Path = Path("logs")
    FACTOR_LIB_DIR: Path = Path("factor_library")
    
    # 数据配置
    DEFAULT_TIMEFRAME: str = "1d"
    SUPPORTED_TIMEFRAMES: List[str] = ["1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "12h", "1d", "1w", "1Mo"]
    SUPPORTED_SYMBOLS: List[str] = ["BTC_USDT", "ETH_USDT", "ADA_USDT", "DOT_USDT", "LINK_USDT"]
    
    # 因子分析配置
    IC_LOOKBACK_PERIOD: int = 252  # IC计算回溯期
    IC_SIGNIFICANCE_LEVEL: float = 0.05  # 显著性水平
    FACTOR_SCORE_WEIGHTS: Dict[str, float] = {
        "ic_mean": 0.3,
        "ic_ir": 0.3,
        "ic_stability": 0.2,
        "turnover": 0.1,
        "uniqueness": 0.1
    }
    
    # 回测配置
    DEFAULT_START_DATE: str = "2020-01-01"
    DEFAULT_END_DATE: str = "2024-12-31"
    DEFAULT_TRANSACTION_COST: float = 0.001  # 0.1%交易成本
    DEFAULT_REBALANCE_FREQ: str = "1d"  # 调仓频率
    
    # 并行计算配置
    MAX_WORKERS: int = 4
    CHUNK_SIZE: int = 1000
    
    # 可视化配置
    PLOTLY_THEME: str = "plotly_white"
    DEFAULT_FIGURE_SIZE: Dict[str, int] = {"width": 1200, "height": 600}
    
    # 性能配置
    CACHE_ENABLED: bool = True
    CACHE_TTL: int = 3600  # 缓存过期时间(秒)
    
    class Config:
        env_file = ".env"
        case_sensitive = False

# 全局配置实例
settings = Settings()

def get_data_file_path(symbol: str, timeframe: str) -> Path:
    """获取数据文件路径"""
    filename = f"cleaned_{symbol}_USDT-{timeframe}-futures.feather"
    return settings.DATA_DIR / filename

def ensure_directories():
    """确保必要的目录存在"""
    for directory in [settings.RESULTS_DIR, settings.LOGS_DIR, settings.FACTOR_LIB_DIR]:
        directory.mkdir(exist_ok=True)

# 初始化目录
ensure_directories()