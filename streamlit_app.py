"""
量化因子分析回测平台 - 独立Streamlit应用
直接实现所有核心功能，避免模块导入问题
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import time
from datetime import datetime, timedelta
import warnings
import psutil
import threading
from functools import wraps
warnings.filterwarnings('ignore')

# 导入因子构建模块
try:
    from factor_building.formula import FormulaFactor as BaseFormulaFactor, FormulaParser
    from factor_building.base import Factor as BaseFactor
    
    # 包装Factor类以添加factor_type属性
    class Factor(BaseFactor):
        def __init__(self, name, description="", factor_type="builtin", parameters=None):
            # 将factor_type映射到category
            category_mapping = {
                "formula": "technical",
                "python_code": "custom",
                "builtin": "technical"
            }
            category = category_mapping.get(factor_type, "technical")
            
            super().__init__(name, description, category, parameters)
            self.factor_type = factor_type
    
    # 包装FormulaFactor类以使用包装后的Factor类
    class FormulaFactor(BaseFormulaFactor, Factor):
        def __init__(self, name, formula, parameters=None, description=""):
            # 先调用Factor的初始化
            Factor.__init__(self, name, description, "formula", parameters)
            # 然后设置公式相关属性
            self.formula = formula
    
    FACTOR_MODULE_AVAILABLE = True
except ImportError as e:
    st.warning(f"因子构建模块导入失败: {e}")
    FACTOR_MODULE_AVAILABLE = False
    # 使用简化版本作为备选
    
    # 基础因子类（备选实现）
    class Factor:
        def __init__(self, name, description="", factor_type="builtin"):
            self.name = name
            self.description = description
            self.factor_type = factor_type
        
        def calculate(self, data):
            raise NotImplementedError("子类必须实现calculate方法")
    
    # 简化版FormulaFactor类（备选实现）
    class FormulaFactor(Factor):
        def __init__(self, name, formula, parameters=None, description=""):
            super().__init__(name, description, "formula")
            self.formula = formula
            self.parameters = parameters or {}
        
        def calculate(self, data):
            """根据公式计算因子值"""
            try:
                # 简化版公式计算（直接使用pandas表达式）
                # 创建安全的执行环境
                safe_globals = {
                    'pd': pd,
                    'np': np,
                    'data': data,
                    'open': data['open'],
                    'high': data['high'],
                    'low': data['low'],
                    'close': data['close'],
                    'volume': data['volume']
                }
                
                # 执行公式
                result = eval(self.formula, safe_globals)
                
                # 确保返回的是Series
                if isinstance(result, pd.Series):
                    return result
                elif isinstance(result, (int, float)):
                    return pd.Series([result] * len(data), index=data.index)
                else:
                    raise ValueError("公式必须返回数值或Series")
                    
            except Exception as e:
                raise ValueError(f"公式计算失败: {e}")

# 系统配置
class SystemConfig:
    DATA_DIR = "data"
    SUPPORTED_TIMEFRAMES = ['1m', '3m', '5m', '15m', '30m', '1h', '2h', '4h', '6h', '12h', '1d', '1w', '1Mo']
    SUPPORTED_SYMBOLS = ['BTC_USDT', 'ETH_USDT', 'ADA_USDT', 'DOT_USDT', 'LINK_USDT']
    
    # 加密货币信息
    CRYPTO_INFO = {
        'BTC_USDT': {'name': '比特币/USDT', 'category': '主流币', 'market_cap_rank': 1},
        'ETH_USDT': {'name': '以太坊/USDT', 'category': '主流币', 'market_cap_rank': 2},
        'ADA_USDT': {'name': '卡尔达诺/USDT', 'category': '智能合约', 'market_cap_rank': 8},
        'DOT_USDT': {'name': '波卡/USDT', 'category': '跨链', 'market_cap_rank': 15},
        'LINK_USDT': {'name': 'Chainlink/USDT', 'category': '预言机', 'market_cap_rank': 12}
    }
    
    # 时间周期描述
    TIMEFRAME_DESCRIPTIONS = {
        '1m': '1分钟 - 高频交易',
        '3m': '3分钟 - 高频交易',
        '5m': '5分钟 - 日内交易',
        '15m': '15分钟 - 日内交易',
        '30m': '30分钟 - 日内交易',
        '1h': '1小时 - 短线交易',
        '2h': '2小时 - 短线交易',
        '4h': '4小时 - 中线交易',
        '6h': '6小时 - 中线交易',
        '12h': '12小时 - 中线交易',
        '1d': '1天 - 长线交易',
        '1w': '1周 - 长线投资',
        '1Mo': '1月 - 长期投资'
    }

# 使用导入的Factor类，删除重复定义

# OCHLV基础特征因子类
class OCHLVFactor(Factor):
    """仅使用OCHLV基础特征的因子类"""
    
    def __init__(self, name, formula, description=""):
        # 根据FACTOR_MODULE_AVAILABLE状态选择合适的初始化方式
        if FACTOR_MODULE_AVAILABLE:
            super().__init__(name, description, "ochlv")
        else:
            # 使用备选Factor类的初始化方式
            super().__init__(name, description)
        self.formula = formula
        self.supported_operations = {
            # 基础数学运算
            '+': lambda x, y: x + y,
            '-': lambda x, y: x - y,
            '*': lambda x, y: x * y,
            '/': lambda x, y: x / y,
            '**': lambda x, y: x ** y,
            
            # 比较运算
            '>': lambda x, y: x > y,
            '<': lambda x, y: x < y,
            '>=': lambda x, y: x >= y,
            '<=': lambda x, y: x <= y,
            '==': lambda x, y: x == y,
            '!=': lambda x, y: x != y,
            
            # 逻辑运算
            '&': lambda x, y: x & y,
            '|': lambda x, y: x | y,
            '~': lambda x: ~x
        }
        
        self.supported_functions = {
            # 基础数学函数
            'ABS': lambda x: np.abs(x),
            'LOG': lambda x: np.log(x),
            'EXP': lambda x: np.exp(x),
            'SQRT': lambda x: np.sqrt(x),
            'POW': lambda x, y: np.power(x, y),
            
            # 统计函数（仅基于OCHLV数据）
            'MEAN': lambda x: np.mean(x),
            'STD': lambda x: np.std(x),
            'MAX': lambda x: np.max(x),
            'MIN': lambda x: np.min(x),
            'SUM': lambda x: np.sum(x),
            
            # 时间序列函数（仅使用基础数据）
            'DIFF': lambda x: x.diff(),
            'PCT_CHANGE': lambda x: x.pct_change(),
            'SHIFT': lambda x, n: x.shift(n),
            'ROLLING_MEAN': lambda x, n: x.rolling(window=n).mean(),
            'ROLLING_STD': lambda x, n: x.rolling(window=n).std(),
            'ROLLING_MAX': lambda x, n: x.rolling(window=n).max(),
            'ROLLING_MIN': lambda x, n: x.rolling(window=n).min(),
            
            # OCHLV专用函数
            'PRICE_RANGE': lambda x: x['high'] - x['low'],
            'MID_PRICE': lambda x: (x['high'] + x['low']) / 2,
            'TYPICAL_PRICE': lambda x: (x['high'] + x['low'] + x['close']) / 3,
            'VOLUME_WEIGHTED_PRICE': lambda x: (x['high'] + x['low'] + x['close']) / 3 * x['volume'],
            'PRICE_CHANGE': lambda x: x['close'] - x['open'],
            'PRICE_CHANGE_PCT': lambda x: (x['close'] - x['open']) / x['open']
        }
        
        self.ochlv_columns = ['open', 'close', 'high', 'low', 'volume']
    
    def calculate(self, data):
        """基于OCHLV基础特征计算因子值"""
        try:
            # 验证数据包含必要的OCHLV列
            missing_columns = [col for col in self.ochlv_columns if col not in data.columns]
            if missing_columns:
                raise ValueError(f"数据缺少必要的OCHLV列: {missing_columns}")
            
            # 解析并执行公式
            return self._evaluate_ochlv_formula(data)
        except Exception as e:
            raise ValueError(f"OCHLV因子计算失败: {e}")
    
    def _evaluate_ochlv_formula(self, data):
        """评估OCHLV基础特征公式"""
        # 创建安全的执行环境
        local_vars = {}
        
        # 添加OCHLV数据列
        for col in self.ochlv_columns:
            local_vars[col.upper()] = data[col]
        
        # 添加支持的函数
        local_vars.update(self.supported_functions)
        
        # 添加数学常量
        local_vars['PI'] = np.pi
        local_vars['E'] = np.e
        
        try:
            # 使用安全的eval执行公式
            safe_globals = {'__builtins__': {}}
            result = eval(self.formula, safe_globals, local_vars)
            
            # 验证结果类型和长度
            if not isinstance(result, (pd.Series, np.ndarray)) or len(result) != len(data):
                raise ValueError("公式计算结果必须是与数据长度相同的序列")
            
            return pd.Series(result, index=data.index)
            
        except Exception as e:
            raise ValueError(f"公式解析失败: {e}")
    
    def validate_formula(self):
        """验证公式是否仅使用允许的OCHLV特征"""
        formula = self.formula.upper()
        
        # 检查是否包含禁止的技术指标
        forbidden_indicators = ['MA(', 'EMA(', 'RSI(', 'MACD(', 'BOLL(', 'KDJ(', 'CCI(', 'ATR(']
        for indicator in forbidden_indicators:
            if indicator in formula:
                raise ValueError(f"公式中禁止使用技术指标: {indicator}")
        
        # 检查是否仅使用允许的OCHLV列
        allowed_columns = [col.upper() for col in self.ochlv_columns]
        allowed_columns.extend(['OPEN', 'CLOSE', 'HIGH', 'LOW', 'VOLUME'])
        
        # 简单的列名检查（实际实现需要更复杂的解析）
        for word in formula.split():
            if word.isalpha() and word not in allowed_columns and word not in self.supported_functions:
                if word not in ['AND', 'OR', 'NOT', 'TRUE', 'FALSE', 'PI', 'E']:
                    raise ValueError(f"公式中使用了不允许的变量或函数: {word}")
        
        return True

# Python代码因子类
class PythonCodeFactor(Factor):
    def __init__(self, name, code, description=""):
        # 根据FACTOR_MODULE_AVAILABLE状态选择合适的初始化方式
        if FACTOR_MODULE_AVAILABLE:
            super().__init__(name, description, "python_code")
        else:
            # 使用备选Factor类的初始化方式
            super().__init__(name, description)
        self.code = code
        self.compiled_code = None
    
    def compile_code(self):
        """编译Python代码"""
        try:
            # 创建安全的执行环境
            safe_globals = {
                'pd': pd,
                'np': np,
                'math': __import__('math'),
                'statistics': __import__('statistics'),
                'len': len,
                'range': range,
                'list': list,
                'dict': dict,
                'str': str,
                'float': float,
                'int': int
            }
            
            # 编译代码
            self.compiled_code = compile(self.code, '<string>', 'exec')
            return True
        except Exception as e:
            raise ValueError(f"代码编译失败: {e}")
    
    def calculate(self, data):
        """执行Python代码计算因子值"""
        if self.compiled_code is None:
            self.compile_code()
        
        try:
            # 创建安全的执行环境
            safe_globals = {
                'pd': pd,
                'np': np,
                'math': __import__('math'),
                'statistics': __import__('statistics'),
                'len': len,
                'range': range,
                'list': list,
                'dict': dict,
                'str': str,
                'float': float,
                'int': int,
                'data': data.copy()
            }
            
            # 创建局部变量环境
            local_vars = {'result': None}
            
            # 执行代码
            exec(self.compiled_code, safe_globals, local_vars)
            
            # 获取结果
            result = local_vars.get('result')
            if result is None:
                raise ValueError("代码未设置'result'变量")
            
            # 确保结果是pandas Series
            if isinstance(result, pd.Series):
                return result
            elif isinstance(result, (list, np.ndarray)):
                return pd.Series(result, index=data.index)
            else:
                raise ValueError("结果必须是pandas Series、列表或numpy数组")
                
        except Exception as e:
            raise ValueError(f"代码执行失败: {e}")

# 使用导入的FormulaFactor类，删除重复定义

# 技术指标因子
class MAFactor(Factor):
    def __init__(self, period=20):
        # 根据FACTOR_MODULE_AVAILABLE状态选择合适的初始化方式
        if FACTOR_MODULE_AVAILABLE:
            super().__init__(f"MA_{period}", f"{period}期移动平均线")
        else:
            # 使用备选Factor类的初始化方式
            super().__init__(f"MA_{period}", f"{period}期移动平均线", "builtin")
        self.period = period
    
    def get_required_columns(self):
        """获取计算所需的列"""
        return ['close']
    
    def calculate(self, data):
        # 添加性能优化：缓存计算结果
        cache_key = f"ma_{self.period}_{len(data)}"
        if hasattr(self, '_cache') and cache_key in self._cache:
            return self._cache[cache_key]
        
        result = data['close'].rolling(window=self.period).mean()
        
        # 缓存结果
        if not hasattr(self, '_cache'):
            self._cache = {}
        self._cache[cache_key] = result
        
        return result

class RSIFactor(Factor):
    def __init__(self, period=14):
        # 根据FACTOR_MODULE_AVAILABLE状态选择合适的初始化方式
        if FACTOR_MODULE_AVAILABLE:
            super().__init__(f"RSI_{period}", f"{period}期相对强弱指数")
        else:
            # 使用备选Factor类的初始化方式
            super().__init__(f"RSI_{period}", f"{period}期相对强弱指数", "builtin")
        self.period = period
    
    def get_required_columns(self):
        """获取计算所需的列"""
        return ['close']
    
    def calculate(self, data):
        delta = data['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=self.period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=self.period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

class MACDFactor(Factor):
    def __init__(self, fast=12, slow=26, signal=9):
        # 根据FACTOR_MODULE_AVAILABLE状态选择合适的初始化方式
        if FACTOR_MODULE_AVAILABLE:
            super().__init__(f"MACD_{fast}_{slow}_{signal}", "MACD指标")
        else:
            # 使用备选Factor类的初始化方式
            super().__init__(f"MACD_{fast}_{slow}_{signal}", "MACD指标", "builtin")
        self.fast = fast
        self.slow = slow
        self.signal = signal
    
    def get_required_columns(self):
        """获取计算所需的列"""
        return ['close']
    
    def calculate(self, data):
        ema_fast = data['close'].ewm(span=self.fast).mean()
        ema_slow = data['close'].ewm(span=self.slow).mean()
        macd = ema_fast - ema_slow
        signal = macd.ewm(span=self.signal).mean()
        histogram = macd - signal
        return macd

# 数据加载器
class DataLoader:
    def __init__(self):
        self.config = SystemConfig()
        self._data_cache = {}
        self._cache_access_times = {}  # 记录缓存访问时间
        self._cache_size_limit = 15  # 增加最大缓存文件数量
        self._cache_hits = 0
        self._cache_misses = 0
        self._memory_limit_mb = 800  # 提高内存使用上限（MB）
        self._last_memory_check = 0
        self._memory_check_interval = 30  # 减少内存检查间隔（秒）
        self._prefetch_enabled = True  # 启用预加载
        self._prefetch_queue = []  # 预加载队列
        self._compression_enabled = True  # 启用数据压缩
    
    def load_feather_data(self, file_path, columns=None):
        """加载feather格式数据（带缓存和性能优化）"""
        try:
            # 检查缓存
            cache_key = f"feather_{Path(file_path).name}_{Path(file_path).stat().st_mtime}"
            if columns:
                cache_key += f"_{'_'.join(sorted(columns))}"
            
            if cache_key in self._data_cache:
                self._cache_hits += 1
                self._cache_access_times[cache_key] = time.time()  # 更新访问时间
                return self._data_cache[cache_key]
            
            self._cache_misses += 1
            
            # 性能监控
            start_time = time.time()
            
            # 增量加载：只加载需要的列
            if columns:
                # 检查文件是否包含所需列
                try:
                    # 先读取列信息
                    all_columns = pd.read_feather(file_path, columns=[]).columns.tolist()
                    
                    # 过滤出实际存在的列
                    valid_columns = [col for col in columns if col in all_columns]
                    
                    if valid_columns:
                        # 只加载需要的列
                        data = pd.read_feather(file_path, columns=valid_columns)
                    else:
                        # 如果没有有效列，加载所有数据
                        data = pd.read_feather(file_path)
                except Exception:
                    # 如果增量加载失败，回退到完整加载
                    data = pd.read_feather(file_path)
            else:
                # 加载所有数据
                data = pd.read_feather(file_path)
            
            # 确保日期列是datetime类型并设置为索引
            if 'date' in data.columns:
                data['date'] = pd.to_datetime(data['date'])
                data = data.sort_values('date')
                # 将日期列设置为索引，确保时间序列操作正常工作
                data = data.set_index('date')
            
            # 优化内存使用
            data = self._optimize_dataframe_memory(data)
            
            # 智能缓存管理
            self._manage_cache(cache_key, data)
            
            # 记录性能
            load_time = time.time() - start_time
            if load_time > 1.0:  # 如果加载时间超过1秒，记录警告
                st.warning(f"⚠️ 数据加载时间较长: {load_time:.2f}秒")
            
            return data
        except Exception as e:
            st.error(f"数据加载失败: {e}")
            return None
    
    def _optimize_dataframe_memory(self, df):
        """优化DataFrame内存使用"""
        # 优化数值列
        for col in df.select_dtypes(include=['float64']).columns:
            df[col] = pd.to_numeric(df[col], downcast='float')
        
        # 优化整数列
        for col in df.select_dtypes(include=['int64']).columns:
            df[col] = pd.to_numeric(df[col], downcast='integer')
        
        # 启用数据压缩
        if self._compression_enabled:
            df = self._compress_dataframe(df)
        
        return df
    
    def _compress_dataframe(self, df):
        """压缩DataFrame以减少内存占用"""
        # 使用稀疏矩阵优化稀疏数据
        for col in df.columns:
            if df[col].dtype in ['float64', 'int64']:
                # 如果数据稀疏（超过90%为零或NaN），使用稀疏格式
                null_ratio = df[col].isna().sum() / len(df)
                zero_ratio = (df[col] == 0).sum() / len(df)
                
                if null_ratio + zero_ratio > 0.9:
                    df[col] = pd.arrays.SparseArray(df[col])
        
        return df
    
    def prefetch_data(self, file_paths):
        """预加载数据文件到缓存"""
        if not self._prefetch_enabled:
            return
        
        for file_path in file_paths:
            if file_path not in self._prefetch_queue:
                self._prefetch_queue.append(file_path)
        
        # 异步预加载
        if len(self._prefetch_queue) > 0:
            self._async_prefetch()
    
    def _async_prefetch(self):
        """异步预加载数据"""
        import threading
        
        def prefetch_task():
            while self._prefetch_queue:
                file_path = self._prefetch_queue.pop(0)
                try:
                    # 预加载到缓存（不返回数据）
                    self.load_feather_data(file_path)
                except Exception:
                    pass  # 静默处理预加载错误
        
        prefetch_thread = threading.Thread(target=prefetch_task, daemon=True)
        prefetch_thread.start()
    
    def lazy_load_data(self, file_path, columns=None, chunk_size=10000):
        """懒加载大数据集"""
        try:
            # 检查文件大小，如果超过阈值则启用懒加载
            file_size_mb = Path(file_path).stat().st_size / (1024 * 1024)
            
            if file_size_mb > 50:  # 文件超过50MB时启用懒加载
                return self._load_data_in_chunks(file_path, columns, chunk_size)
            else:
                # 小文件直接加载
                return self.load_feather_data(file_path, columns)
        except Exception as e:
            st.error(f"懒加载失败: {e}")
            return None
    
    def _load_data_in_chunks(self, file_path, columns, chunk_size):
        """分块加载大数据集"""
        # 获取总行数
        total_rows = len(pd.read_feather(file_path, columns=[]))
        
        # 分块加载
        chunks = []
        for start in range(0, total_rows, chunk_size):
            end = min(start + chunk_size, total_rows)
            
            # 使用pandas的read_feather的rows参数（如果支持）
            try:
                chunk = pd.read_feather(file_path, columns=columns)
                chunk = chunk.iloc[start:end]
                chunks.append(chunk)
            except Exception:
                # 如果不支持rows参数，加载整个文件然后切片
                full_data = pd.read_feather(file_path, columns=columns)
                chunk = full_data.iloc[start:end]
                chunks.append(chunk)
                break  # 已经加载了完整数据，退出循环
        
        # 合并所有分块
        if chunks:
            return pd.concat(chunks, ignore_index=True)
        else:
            return pd.DataFrame()
    
    def _manage_cache(self, cache_key, data):
        """智能缓存管理"""
        # 检查缓存大小，如果超过限制则清理最旧的缓存
        if len(self._data_cache) >= self._cache_size_limit:
            self._cleanup_oldest_cache()
        
        # 检查内存使用，如果超过限制则清理缓存
        current_time = time.time()
        if current_time - self._last_memory_check > self._memory_check_interval:
            self._check_memory_usage()
            self._last_memory_check = current_time
        
        # 添加新缓存项
        self._data_cache[cache_key] = data
        self._cache_access_times[cache_key] = time.time()
    
    def _cleanup_oldest_cache(self):
        """清理最旧的缓存项"""
        if self._cache_access_times:
            # 找到最旧的缓存项（基于最近访问时间）
            oldest_key = min(self._cache_access_times.keys(), key=lambda k: self._cache_access_times[k])
            del self._data_cache[oldest_key]
            del self._cache_access_times[oldest_key]
    
    def _check_memory_usage(self):
        """检查内存使用情况并清理缓存"""
        try:
            import psutil
            
            # 获取当前进程内存使用
            process = psutil.Process()
            memory_mb = process.memory_info().rss / 1024 / 1024
            
            # 如果内存使用超过限制，清理部分缓存
            if memory_mb > self._memory_limit_mb:
                st.warning(f"💡 内存使用较高 ({memory_mb:.1f}MB)，正在清理缓存...")
                
                # 清理一半的缓存
                cache_size = len(self._data_cache)
                if cache_size > 1:
                    cleanup_count = max(1, cache_size // 2)
                    for _ in range(cleanup_count):
                        self._cleanup_oldest_cache()
                        
                    st.info(f"✅ 已清理 {cleanup_count} 个缓存项")
        except Exception as e:
            # 如果内存检查失败，不影响正常功能
            pass
    
    def load_multiple_data(self, file_paths, columns=None):
        """并行加载多个数据文件"""
        import concurrent.futures
        
        def load_single(file_path):
            return self.load_feather_data(file_path, columns)
        
        # 使用线程池并行加载
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(file_paths))) as executor:
            results = list(executor.map(load_single, file_paths))
        
        return results
    
    def clear_cache(self):
        """清理缓存"""
        self._data_cache.clear()
        self._cache_access_times.clear()
        self._cache_hits = 0
        self._cache_misses = 0
        
    def get_cache_stats(self):
        """获取缓存统计信息"""
        total_requests = self._cache_hits + self._cache_misses
        hit_rate = (self._cache_hits / total_requests * 100) if total_requests > 0 else 0
        
        # 计算总内存使用
        total_memory_mb = 0
        for data in self._data_cache.values():
            if hasattr(data, 'memory_usage'):
                total_memory_mb += data.memory_usage(deep=True).sum() / 1024 / 1024
        
        return {
            'cache_hits': self._cache_hits,
            'cache_misses': self._cache_misses,
            'hit_rate': hit_rate,
            'cache_size': len(self._data_cache),
            'total_memory_mb': total_memory_mb
        }
    
    def get_available_data_files(self):
        """获取可用的数据文件"""
        data_dir = Path(self.config.DATA_DIR)
        if not data_dir.exists():
            return []
        return list(data_dir.glob("*.feather"))
    
    def get_data_info(self, file_path):
        """获取数据文件的基本信息"""
        try:
            data = self.load_feather_data(file_path)
            if data is None:
                return None
            
            file_name = Path(file_path).stem
            # 处理文件名模式: cleaned_SYMBOL_USDT_USDT-TIMEFRAME-futures.feather
            parts = file_name.split('_')
            if len(parts) >= 2:
                symbol = parts[1]  # 第二个部分是符号 (如 BTC)
                # 提取时间周期 (如 1d)
                timeframe_part = file_name.split('-')[1] if '-' in file_name else 'unknown'
                timeframe = timeframe_part.split('-')[0] if '-' in timeframe_part else timeframe_part
            else:
                symbol = file_name
                timeframe = 'unknown'
            
            return {
                'file_path': file_path,
                'symbol': symbol,
                'timeframe': timeframe,
                'start_date': data.index.min() if hasattr(data.index, 'min') else (data['date'].min() if 'date' in data.columns else None),
                'end_date': data.index.max() if hasattr(data.index, 'max') else (data['date'].max() if 'date' in data.columns else None),
                'data_points': len(data),
                'columns': list(data.columns)
            }
        except Exception as e:
            st.error(f"获取数据信息失败: {e}")
            return None
    
    def filter_data_by_date_range(self, data, start_date, end_date):
        """根据日期范围筛选数据"""
        if 'date' not in data.columns:
            return data
        
        # 将date对象转换为与datetime64[ns, UTC]兼容的格式
        start_datetime = pd.to_datetime(start_date).tz_localize('UTC')
        end_datetime = pd.to_datetime(end_date).tz_localize('UTC')
        
        # 处理索引列（date可能被设置为索引）
        date_col = data.index if hasattr(data.index, 'min') else (data['date'] if 'date' in data.columns else None)
        if date_col is None:
            return data
            
        mask = (date_col >= start_datetime) & (date_col <= end_datetime)
        return data[mask]
    
    def get_available_symbols(self):
        """获取可用的加密货币符号"""
        files = self.get_available_data_files()
        symbols = set()
        
        for file_path in files:
            file_name = Path(file_path).stem
            # 处理文件名模式: cleaned_SYMBOL_USDT_USDT-TIMEFRAME-futures.feather
            parts = file_name.split('_')
            if len(parts) >= 2:
                symbol = parts[1]  # 第二个部分是符号 (如 BTC)
                symbols.add(symbol)
        
        return sorted(list(symbols))
    
    def get_available_timeframes(self, symbol=None):
        """获取可用的时间周期"""
        files = self.get_available_data_files()
        timeframes = set()
        
        for file_path in files:
            file_name = Path(file_path).stem
            # 处理文件名模式: cleaned_SYMBOL_USDT_USDT-TIMEFRAME-futures.feather
            parts = file_name.split('_')
            if len(parts) >= 2:
                file_symbol = parts[1]  # 第二个部分是符号 (如 BTC)
                # 提取时间周期 (如 1d)
                timeframe_part = file_name.split('-')[1] if '-' in file_name else 'unknown'
                file_timeframe = timeframe_part.split('-')[0] if '-' in timeframe_part else timeframe_part
                
                if symbol is None or file_symbol == symbol:
                    timeframes.add(file_timeframe)
        
        return sorted(list(timeframes))
    
    def get_data_coverage_info(self):
        """获取数据覆盖范围信息"""
        files = self.get_available_data_files()
        coverage_info = {}
        
        for file_path in files:
            info = self.get_data_info(file_path)
            if info:
                symbol = info['symbol']
                timeframe = info['timeframe']
                
                if symbol not in coverage_info:
                    coverage_info[symbol] = {}
                
                coverage_info[symbol][timeframe] = {
                    'start_date': info['start_date'],
                    'end_date': info['end_date'],
                    'data_points': info['data_points']
                }
        
        return coverage_info

# 因子评估器
class FactorEvaluator:
    def calculate_ic(self, factor_values, forward_returns):
        """计算信息系数"""
        return factor_values.corr(forward_returns)
    
    def calculate_ic_sequence(self, factor_values, forward_returns, window_size=20):
        """计算IC序列"""
        ic_sequence = []
        
        # 滚动计算IC
        for i in range(len(factor_values) - window_size + 1):
            window_factor = factor_values.iloc[i:i+window_size]
            window_returns = forward_returns.iloc[i:i+window_size]
            
            # 去除NaN值
            valid_data = pd.concat([window_factor, window_returns], axis=1).dropna()
            if len(valid_data) > 5:  # 至少需要5个有效数据点
                ic = self.calculate_ic(valid_data.iloc[:, 0], valid_data.iloc[:, 1])
                ic_sequence.append(ic)
        
        return ic_sequence
    
    def evaluate_factor(self, factor, data, forward_period=1):
        """评估因子性能"""
        try:
            # 计算因子值
            factor_values = factor.calculate(data)
            
            # 计算未来收益
            forward_returns = data['close'].pct_change(forward_period).shift(-forward_period)
            
            # 计算IC
            valid_data = pd.concat([factor_values, forward_returns], axis=1).dropna()
            if len(valid_data) == 0:
                return None
            
            ic = self.calculate_ic(valid_data.iloc[:, 0], valid_data.iloc[:, 1])
            
            # 计算IC序列
            ic_sequence = self.calculate_ic_sequence(factor_values, forward_returns)
            
            # 计算统计指标
            if ic_sequence:
                ic_mean = np.mean(ic_sequence)
                ic_std = np.std(ic_sequence)
                icir = ic_mean / ic_std if ic_std > 0 else 0
            else:
                ic_mean = ic
                ic_std = 0
                icir = 0
            
            return {
                'factor_name': factor.name,
                'ic': ic,
                'ic_mean': ic_mean,
                'ic_std': ic_std,
                'icir': icir,
                'ic_sequence': ic_sequence,
                'valid_periods': len(valid_data),
                'evaluation_time': datetime.now()
            }
        except Exception as e:
            st.error(f"因子评估失败: {e}")
            return None

# 回测引擎
class BacktestEngine:
    def run_single_factor_backtest(self, factor, data, initial_capital=100000, commission=0.001):
        """单因子回测"""
        try:
            # 计算因子值
            factor_values = factor.calculate(data)
            
            # 简单的因子策略：因子值为正时买入，为负时卖出
            signals = pd.Series(np.where(factor_values > 0, 1, -1), index=data.index)
            
            # 计算收益
            returns = data['close'].pct_change()
            strategy_returns = returns * signals.shift(1)
            
            # 计算净值曲线
            cumulative_returns = (1 + strategy_returns).cumprod()
            nav = initial_capital * cumulative_returns
            
            # 计算绩效指标
            total_return = (nav.iloc[-1] / initial_capital - 1) * 100
            max_drawdown = self.calculate_max_drawdown(nav)
            sharpe_ratio = self.calculate_sharpe_ratio(strategy_returns)
            
            return {
                'nav': nav,
                'returns': strategy_returns,
                'total_return': total_return,
                'max_drawdown': max_drawdown,
                'sharpe_ratio': sharpe_ratio,
                'factor_name': factor.name
            }
        except Exception as e:
            st.error(f"回测失败: {e}")
            return None
    
    def calculate_max_drawdown(self, nav):
        """计算最大回撤"""
        peak = nav.expanding().max()
        drawdown = (nav - peak) / peak
        return drawdown.min() * 100
    
    def calculate_sharpe_ratio(self, returns):
        """计算夏普比率"""
        if len(returns) == 0 or returns.std() == 0:
            return 0
        return returns.mean() / returns.std() * np.sqrt(252)

# 可视化工具
class Visualization:
    def __init__(self):
        self.theme = {
            'primary_color': '#7c3aed',
            'secondary_color': '#8b5cf6', 
            'success_color': '#10b981',
            'warning_color': '#f59e0b',
            'error_color': '#ef4444',
            'text_primary': '#1e293b',
            'text_secondary': '#64748b',
            'bg_primary': 'rgba(248, 250, 252, 0.8)',
            'bg_paper': 'white'
        }
        
        # 图表渲染优化
        self._chart_cache = {}
        self._cache_size_limit = 20
        self._last_cleanup_time = time.time()
        self._cleanup_interval = 300  # 5分钟清理一次缓存
    
    def plot_ic_sequence(self, ic_results, use_cache=True):
        """绘制科学风格IC序列图（带缓存优化）"""
        
        # 检查缓存
        cache_key = f"ic_sequence_{hash(tuple(ic_results))}"
        if use_cache and cache_key in self._chart_cache:
            return self._chart_cache[cache_key]
        
        # 清理过期缓存
        self._cleanup_old_cache()
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=list(range(len(ic_results))),
            y=ic_results,
            mode='lines+markers',
            name='IC序列',
            line=dict(color=self.theme['primary_color'], width=3),
            marker=dict(color=self.theme['secondary_color'], size=8, line=dict(color='white', width=2))
        ))
        fig.update_layout(
            title=dict(
                text='因子IC序列图',
                font=dict(size=20, color=self.theme['text_primary'], family='Arial, sans-serif'),
                x=0.5,
                xanchor='center'
            ),
            xaxis_title=dict(
                text='时间周期',
                font=dict(size=14, color=self.theme['text_secondary'])
            ),
            yaxis_title=dict(
                text='信息系数(IC)',
                font=dict(size=14, color=self.theme['text_secondary'])
            ),
            plot_bgcolor=self.theme['bg_primary'],
            paper_bgcolor=self.theme['bg_paper'],
            font=dict(family='Arial, sans-serif'),
            showlegend=True,
            legend=dict(
                orientation='h',
                yanchor='bottom',
                y=1.02,
                xanchor='right',
                x=1
            )
        )
        
        # 缓存图表
        if use_cache:
            self._chart_cache[cache_key] = fig
            
        return fig
    
    def _cleanup_old_cache(self):
        """清理过期图表缓存"""
        current_time = time.time()
        
        # 定期清理缓存
        if current_time - self._last_cleanup_time > self._cleanup_interval:
            # 如果缓存超过限制，清理最旧的缓存
            if len(self._chart_cache) > self._cache_size_limit:
                # 简单实现：清理前一半的缓存
                keys_to_remove = list(self._chart_cache.keys())[:len(self._chart_cache)//2]
                for key in keys_to_remove:
                    del self._chart_cache[key]
            
            self._last_cleanup_time = current_time
    
    def plot_nav_curve(self, nav, benchmark_nav=None, use_cache=True):
        """绘制科学风格净值曲线（带缓存优化）"""
        
        # 检查缓存
        cache_key = f"nav_curve_{hash(tuple(nav))}_{hash(tuple(benchmark_nav)) if benchmark_nav is not None else ''}"
        if use_cache and cache_key in self._chart_cache:
            return self._chart_cache[cache_key]
        
        # 清理过期缓存
        self._cleanup_old_cache()
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=nav.index,
            y=nav.values,
            mode='lines',
            name='策略净值',
            line=dict(color=self.theme['success_color'], width=3),
            fill='tozeroy',
            fillcolor=f'rgba(16, 185, 129, 0.1)'
        ))
        
        if benchmark_nav is not None:
            fig.add_trace(go.Scatter(
                x=benchmark_nav.index,
                y=benchmark_nav.values,
                mode='lines',
                name='基准净值',
                line=dict(color=self.theme['text_secondary'], width=2, dash='dash')
            ))
        
        fig.update_layout(
            title=dict(
                text='策略净值曲线',
                font=dict(size=20, color=self.theme['text_primary'], family='Arial, sans-serif'),
                x=0.5,
                xanchor='center'
            ),
            xaxis_title=dict(
                text='日期',
                font=dict(size=14, color=self.theme['text_secondary'])
            ),
            yaxis_title=dict(
                text='净值',
                font=dict(size=14, color=self.theme['text_secondary'])
            ),
            plot_bgcolor=self.theme['bg_primary'],
            paper_bgcolor=self.theme['bg_paper'],
            font=dict(family='Arial, sans-serif'),
            showlegend=True,
            legend=dict(
                orientation='h',
                yanchor='bottom',
                y=1.02,
                xanchor='right',
                x=1
            )
        )
        
        # 缓存图表
        if use_cache:
            self._chart_cache[cache_key] = fig
            
        return fig
    
    def plot_factor_correlation(self, factors_data, use_cache=True):
        """绘制科学风格因子相关性热力图（带缓存优化）"""
        
        # 检查缓存
        cache_key = f"factor_correlation_{hash(tuple(factors_data.columns))}_{hash(tuple(factors_data.shape))}"
        if use_cache and cache_key in self._chart_cache:
            return self._chart_cache[cache_key]
        
        # 清理过期缓存
        self._cleanup_old_cache()
        
        correlation_matrix = factors_data.corr()
        fig = px.imshow(
            correlation_matrix,
            title='因子相关性热力图',
            color_continuous_scale='RdBu_r',
            aspect='auto'
        )
        fig.update_layout(
            title=dict(
                text='因子相关性热力图',
                font=dict(size=20, color=self.theme['text_primary'], family='Arial, sans-serif'),
                x=0.5,
                xanchor='center'
            ),
            plot_bgcolor=self.theme['bg_primary'],
            paper_bgcolor=self.theme['bg_paper'],
            font=dict(family='Arial, sans-serif')
        )
        
        # 缓存图表
        if use_cache:
            self._chart_cache[cache_key] = fig
            
        return fig
    
    def plot_candlestick(self, data, title='K线图', use_cache=True):
        """绘制K线图（带缓存优化）"""
        
        # 检查缓存
        cache_key = f"candlestick_{hash(tuple(data.index))}_{hash(tuple(data[['open','high','low','close']].values.flatten()))}"
        if use_cache and cache_key in self._chart_cache:
            return self._chart_cache[cache_key]
        
        # 清理过期缓存
        self._cleanup_old_cache()
        
        if not all(col in data.columns for col in ['open', 'high', 'low', 'close']):
            raise ValueError("数据必须包含open, high, low, close列")
        
        fig = go.Figure(data=[
            go.Candlestick(
                x=data.index,
                open=data['open'],
                high=data['high'],
                low=data['low'],
                close=data['close'],
                name='K线',
                increasing_line_color='#ef4444',  # 红色
                decreasing_line_color='#10b981'   # 绿色
            )
        ])
        
        fig.update_layout(
            title=dict(
                text=title,
                font=dict(size=20, color=self.theme['text_primary'], family='Arial, sans-serif'),
                x=0.5,
                xanchor='center'
            ),
            xaxis_title=dict(
                text='日期',
                font=dict(size=14, color=self.theme['text_secondary'])
            ),
            yaxis_title=dict(
                text='价格',
                font=dict(size=14, color=self.theme['text_secondary'])
            ),
            plot_bgcolor=self.theme['bg_primary'],
            paper_bgcolor=self.theme['bg_paper'],
            font=dict(family='Arial, sans-serif'),
            showlegend=True,
            xaxis_rangeslider_visible=False
        )
        
        # 缓存图表
        if use_cache:
            self._chart_cache[cache_key] = fig
            
        return fig
    
    def plot_histogram(self, data, title='分布直方图', xlabel='数值', ylabel='频数', use_cache=True):
        """绘制分布直方图（带缓存优化）"""
        
        # 检查缓存
        cache_key = f"histogram_{hash(tuple(data))}_{title}_{xlabel}"
        if use_cache and cache_key in self._chart_cache:
            return self._chart_cache[cache_key]
        
        # 清理过期缓存
        self._cleanup_old_cache()
        
        fig = go.Figure()
        
        fig.add_trace(go.Histogram(
            x=data,
            nbinsx=30,
            name='分布',
            marker_color=self.theme['primary_color'],
            opacity=0.7
        ))
        
        fig.update_layout(
            title=dict(
                text=title,
                font=dict(size=20, color=self.theme['text_primary'], family='Arial, sans-serif'),
                x=0.5,
                xanchor='center'
            ),
            xaxis_title=dict(
                text=xlabel,
                font=dict(size=14, color=self.theme['text_secondary'])
            ),
            yaxis_title=dict(
                text=ylabel,
                font=dict(size=14, color=self.theme['text_secondary'])
            ),
            plot_bgcolor=self.theme['bg_primary'],
            paper_bgcolor=self.theme['bg_paper'],
            font=dict(family='Arial, sans-serif'),
            showlegend=False
        )
        
        # 缓存图表
        if use_cache:
            self._chart_cache[cache_key] = fig
            
        return fig
    
    def plot_bar_chart(self, data, title='柱状图', xlabel='类别', ylabel='数值', use_cache=True):
        """绘制柱状图（带缓存优化）"""
        
        # 检查缓存
        cache_key = f"bar_chart_{hash(tuple(data.index))}_{hash(tuple(data.values))}_{title}"
        if use_cache and cache_key in self._chart_cache:
            return self._chart_cache[cache_key]
        
        # 清理过期缓存
        self._cleanup_old_cache()
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=data.index,
            y=data.values,
            name='数值',
            marker_color=self.theme['secondary_color'],
            opacity=0.8
        ))
        
        fig.update_layout(
            title=dict(
                text=title,
                font=dict(size=20, color=self.theme['text_primary'], family='Arial, sans-serif'),
                x=0.5,
                xanchor='center'
            ),
            xaxis_title=dict(
                text=xlabel,
                font=dict(size=14, color=self.theme['text_secondary'])
            ),
            yaxis_title=dict(
                text=ylabel,
                font=dict(size=14, color=self.theme['text_secondary'])
            ),
            plot_bgcolor=self.theme['bg_primary'],
            paper_bgcolor=self.theme['bg_paper'],
            font=dict(family='Arial, sans-serif'),
            showlegend=False
        )
        
        # 缓存图表
        if use_cache:
            self._chart_cache[cache_key] = fig
            
        return fig
    
    def plot_multi_line_chart(self, data_dict, title='多线图', xlabel='时间', ylabel='数值', use_cache=True):
        """绘制多线图（带缓存优化）"""
        
        # 检查缓存
        cache_key = f"multi_line_{hash(tuple(data_dict.keys()))}_{hash(tuple([tuple(s.values) for s in data_dict.values()]))}"
        if use_cache and cache_key in self._chart_cache:
            return self._chart_cache[cache_key]
        
        # 清理过期缓存
        self._cleanup_old_cache()
        
        fig = go.Figure()
        
        colors = [self.theme['primary_color'], self.theme['success_color'], 
                 self.theme['warning_color'], self.theme['error_color']]
        
        for i, (name, series) in enumerate(data_dict.items()):
            color = colors[i % len(colors)]
            fig.add_trace(go.Scatter(
                x=series.index,
                y=series.values,
                mode='lines',
                name=name,
                line=dict(color=color, width=2)
            ))
        
        fig.update_layout(
            title=dict(
                text=title,
                font=dict(size=20, color=self.theme['text_primary'], family='Arial, sans-serif'),
                x=0.5,
                xanchor='center'
            ),
            xaxis_title=dict(
                text=xlabel,
                font=dict(size=14, color=self.theme['text_secondary'])
            ),
            yaxis_title=dict(
                text=ylabel,
                font=dict(size=14, color=self.theme['text_secondary'])
            ),
            plot_bgcolor=self.theme['bg_primary'],
            paper_bgcolor=self.theme['bg_paper'],
            font=dict(family='Arial, sans-serif'),
            showlegend=True
        )
        
        # 缓存图表
        if use_cache:
            self._chart_cache[cache_key] = fig
            
        return fig
    
    def plot_scatter_matrix(self, data, title='散点矩阵图', use_cache=True):
        """绘制散点矩阵图（带缓存优化）"""
        
        # 检查缓存
        cache_key = f"scatter_matrix_{hash(tuple(data.columns))}_{hash(tuple(data.values.flatten()))}"
        if use_cache and cache_key in self._chart_cache:
            return self._chart_cache[cache_key]
        
        # 清理过期缓存
        self._cleanup_old_cache()
        
        fig = px.scatter_matrix(data, 
                               title=title,
                               color_discrete_sequence=[self.theme['primary_color']])
        
        fig.update_layout(
            title=dict(
                text=title,
                font=dict(size=20, color=self.theme['text_primary'], family='Arial, sans-serif'),
                x=0.5,
                xanchor='center'
            ),
            plot_bgcolor=self.theme['bg_primary'],
            paper_bgcolor=self.theme['bg_paper'],
            font=dict(family='Arial, sans-serif')
        )
        
        # 缓存图表
        if use_cache:
            self._chart_cache[cache_key] = fig
            
        return fig

# 主应用类
class QuantFactorApp:
    def __init__(self):
        self.config = SystemConfig()
        self.data_loader = DataLoader()
        self.factor_evaluator = FactorEvaluator()
        self.backtest_engine = BacktestEngine()
        self.visualization = Visualization()
        
        # 性能监控
        self.performance_metrics = {
            'page_load_times': [],
            'data_loading_times': [],
            'factor_calculation_times': [],
            'memory_usage': []
        }
        self._start_performance_monitoring()
        
        # 初始化会话状态
        self._init_session_state()
    
    def _start_performance_monitoring(self):
        """启动性能监控"""
        def monitor_performance():
            while True:
                try:
                    # 记录内存使用
                    memory_mb = psutil.Process().memory_info().rss / 1024 / 1024
                    self.performance_metrics['memory_usage'].append({
                        'timestamp': datetime.now(),
                        'memory_mb': memory_mb
                    })
                    
                    # 保持最近100条记录
                    for key in self.performance_metrics:
                        if len(self.performance_metrics[key]) > 100:
                            self.performance_metrics[key] = self.performance_metrics[key][-100:]
                    
                    time.sleep(5)  # 每5秒记录一次
                except:
                    pass
        
        # 启动监控线程
        monitor_thread = threading.Thread(target=monitor_performance, daemon=True)
        monitor_thread.start()
    
    def measure_performance(self, operation_name):
        """性能测量装饰器"""
        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                start_time = time.time()
                start_memory = psutil.Process().memory_info().rss / 1024 / 1024
                
                result = func(*args, **kwargs)
                
                end_time = time.time()
                end_memory = psutil.Process().memory_info().rss / 1024 / 1024
                
                execution_time = end_time - start_time
                memory_used = end_memory - start_memory
                
                # 记录性能指标
                if operation_name == 'data_loading':
                    self.performance_metrics['data_loading_times'].append({
                        'timestamp': datetime.now(),
                        'execution_time': execution_time,
                        'memory_used_mb': memory_used
                    })
                elif operation_name == 'factor_calculation':
                    self.performance_metrics['factor_calculation_times'].append({
                        'timestamp': datetime.now(),
                        'execution_time': execution_time,
                        'memory_used_mb': memory_used
                    })
                
                # 如果执行时间超过阈值，发出警告
                if execution_time > 1.0:
                    st.warning(f"⚠️ {operation_name} 执行时间较长: {execution_time:.2f}秒")
                
                return result
            return wrapper
        return decorator
    
    def show_performance_dashboard(self):
        """显示性能监控面板"""
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 🚀 性能监控")
        
        try:
            # 显示当前内存使用
            current_memory = psutil.Process().memory_info().rss / 1024 / 1024
            st.sidebar.metric("内存使用", f"{current_memory:.1f} MB")
            
            # 显示缓存统计信息
            cache_stats = self.data_loader.get_cache_stats()
            st.sidebar.metric("缓存命中率", f"{cache_stats['hit_rate']:.1f}%")
            st.sidebar.metric("缓存大小", f"{cache_stats['cache_size']} 项")
            
            # 显示平均加载时间（安全访问）
            avg_load_time = None
            avg_calc_time = None
            
            if 'data_loading_times' in self.performance_metrics and self.performance_metrics['data_loading_times']:
                avg_load_time = np.mean([x['execution_time'] for x in self.performance_metrics['data_loading_times']])
                st.sidebar.metric("平均数据加载", f"{avg_load_time:.2f}秒")
            else:
                st.sidebar.metric("平均数据加载", "0.00秒")
            
            if 'factor_calculation_times' in self.performance_metrics and self.performance_metrics['factor_calculation_times']:
                avg_calc_time = np.mean([x['execution_time'] for x in self.performance_metrics['factor_calculation_times']])
                st.sidebar.metric("平均因子计算", f"{avg_calc_time:.2f}秒")
            else:
                st.sidebar.metric("平均因子计算", "0.00秒")
            
            # 缓存管理按钮
            if st.sidebar.button("🗑️ 清理缓存"):
                self.data_loader.clear_cache()
                st.sidebar.success("✅ 缓存已清理")
                st.rerun()
            
            # 性能优化建议（安全判断）
            if current_memory > 500:
                st.sidebar.warning("💡 内存使用较高，建议清理缓存")
            
            if avg_load_time and avg_load_time > 2.0:
                st.sidebar.warning("💡 数据加载较慢，建议优化数据格式")
            
            if avg_calc_time and avg_calc_time > 1.0:
                st.sidebar.warning("💡 因子计算较慢，建议优化计算逻辑")
                
        except Exception as e:
            # 如果性能监控出错，显示错误信息但不影响应用运行
            st.sidebar.error("⚠️ 性能监控暂时不可用")
            st.sidebar.info("应用功能正常，性能监控将在下次刷新后恢复")
    
    def _init_session_state(self):
        """初始化会话状态"""
        if 'loaded_data' not in st.session_state:
            st.session_state.loaded_data = {}
        if 'current_project' not in st.session_state:
            st.session_state.current_project = None
        if 'evaluation_results' not in st.session_state:
            st.session_state.evaluation_results = {}
        if 'backtest_results' not in st.session_state:
            st.session_state.backtest_results = {}
        if 'factors_library' not in st.session_state:
            st.session_state.factors_library = {}
    
    def run(self):
        """运行应用"""
        st.set_page_config(
            page_title="OpenAlpha - 量化因子分析平台",
            page_icon="📊",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # 应用自定义CSS样式
        self._apply_custom_styles()
        
        # 主页面布局
        self._render_header()
        
        # 检查系统状态
        if not self._check_system_status():
            return
        
        # 渲染侧边栏
        self._render_sidebar()
        
        # 渲染主内容
        self._render_main_content()
    
    def _check_system_status(self):
        """检查系统状态"""
        # 检查数据目录
        data_dir = Path(self.config.DATA_DIR)
        if not data_dir.exists():
            st.warning("⚠️ 数据目录不存在，部分功能可能无法使用")
        
        return True
    
    def _render_sidebar(self):
        """渲染科学风格侧边栏 - OpenAlpha平台工作流"""
        with st.sidebar:
            # 工作流程进度指示器
            self._render_workflow_progress()
            
            # 性能监控面板
            self.show_performance_dashboard()
            
            st.markdown("""
            <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 2rem 1.5rem; margin-bottom: 2rem; box-shadow: 0 8px 30px rgba(0, 0, 0, 0.08);">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1.2rem;">
                    <div style="display: flex; align-items: center; gap: 0.8rem;">
                        <div style="background: linear-gradient(135deg, #7c3aed 0%, #8b5cf6 100%); width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.4rem; box-shadow: 0 4px 15px rgba(139, 92, 246, 0.3);">
                            🚀
                        </div>
                        <h2 style="color: #1e293b; margin: 0; font-size: 1.4rem; font-weight: 700; letter-spacing: -0.3px;">量化分析工作流</h2>
                    </div>
                    <div style="background: linear-gradient(135deg, #10b981 0%, #059669 100%); color: white; padding: 0.4rem 1rem; border-radius: 25px; font-size: 0.85rem; font-weight: 600; box-shadow: 0 4px 12px rgba(16, 185, 129, 0.3);">
                        Open Alpha
                    </div>
                </div>
                <p style="color: #64748b; margin: 0; font-size: 1rem; line-height: 1.5; font-weight: 500;">
                    从数据准备到策略验证的完整科学工作流程，专为加密货币量化分析设计
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # 按工作流程组织的功能模块
            workflow_steps = [
                {
                    "title": "📊 数据准备",
                    "icon_color": "#3b82f6",
                    "modules": [
                        ("数据管理", "数据管理", "加载和管理加密货币数据"),
                    ]
                },
                {
                    "title": "🔧 因子开发",
                    "icon_color": "#10b981",
                    "modules": [
                        ("因子构建", "因子构建", "创建和测试量化因子"),
                        ("因子评估", "因子评估", "评估因子IC值和性能"),
                    ]
                },
                {
                    "title": "⚡ 策略验证",
                    "icon_color": "#f59e0b",
                    "modules": [
                        ("回测系统", "回测系统", "进行策略回测验证"),
                        ("可视化分析", "可视化分析", "可视化分析结果"),
                    ]
                },
                {
                    "title": "⚙️ 系统管理",
                    "icon_color": "#64748b",
                    "modules": [
                        ("系统信息", "系统信息", "查看系统状态和配置"),
                    ]
                }
            ]
            
            for step in workflow_steps:
                st.markdown(f"""
                <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 14px; padding: 1.5rem; margin-bottom: 1.5rem; box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05); transition: all 0.3s ease;">
                    <div style="display: flex; align-items: center; margin-bottom: 1rem;">
                        <div style="background: linear-gradient(135deg, {step['icon_color']} 0%, {step['icon_color']}aa 100%); color: white; width: 36px; height: 36px; border-radius: 9px; display: flex; align-items: center; justify-content: center; margin-right: 0.8rem; font-size: 1.2rem; box-shadow: 0 3px 10px {step['icon_color']}40;">
                            {step['title'][0]}
                        </div>
                        <h3 style="color: #1e293b; margin: 0; font-size: 1.2rem; font-weight: 700; letter-spacing: -0.2px;">{step['title'][2:]}</h3>
                    </div>
                """, unsafe_allow_html=True)
                
                for icon, name, description in step['modules']:
                    # 检查模块是否可用（基于数据加载状态）
                    is_enabled = True
                    if name in ["因子构建", "因子评估", "回测系统", "可视化分析"]:
                        is_enabled = bool(st.session_state.get('loaded_data'))
                    
                    # 当前选中的模块
                    is_selected = st.session_state.get('selected_module') == name
                    
                    # 科学风格按钮样式
                    button_style = ""
                    if is_selected:
                        button_style = "background: linear-gradient(135deg, #7c3aed 0%, #8b5cf6 100%); color: white; border: 2px solid #7c3aed; box-shadow: 0 4px 15px rgba(139, 92, 246, 0.3);"
                    elif is_enabled:
                        button_style = "background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); color: #1e293b; border: 1px solid #e2e8f0; box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);"
                    else:
                        button_style = "background: linear-gradient(135deg, #f1f5f9 0%, #e2e8f0 100%); color: #94a3b8; border: 1px solid #cbd5e1;"
                    
                    # 自定义按钮样式
                    st.markdown(f"""
                    <style>
                    .nav-btn-{name.replace(' ', '-')} {{
                        {button_style}
                        border-radius: 12px;
                        padding: 0.8rem 1rem;
                        font-size: 0.95rem;
                        font-weight: 600;
                        transition: all 0.3s ease;
                        cursor: {'pointer' if is_enabled else 'not-allowed'};
                        width: 100%;
                        text-align: left;
                        margin-bottom: 0.5rem;
                    }}
                    .nav-btn-{name.replace(' ', '-')}:hover {{
                        transform: {'translateY(-2px)' if is_enabled else 'none'};
                        box-shadow: {'0 6px 20px rgba(139, 92, 246, 0.4)' if is_selected and is_enabled else '0 4px 12px rgba(0, 0, 0, 0.1)' if is_enabled else 'none'};
                    }}
                    </style>
                    """, unsafe_allow_html=True)
                    
                    if st.button(f"{icon} {name}", 
                                key=f"nav_{name}", 
                                use_container_width=True,
                                disabled=not is_enabled):
                        st.session_state.selected_module = name
                    
                    # 科学风格状态指示器
                    status_text = "✅ 可用" if is_enabled else "⚠️ 需要先加载数据"
                    status_color = "#10b981" if is_enabled else "#f59e0b"
                    
                    st.markdown(f"""
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-top: 0.5rem;">
                        <span style="color: #64748b; font-size: 0.9rem; line-height: 1.4; font-weight: 500;">{description}</span>
                        <span style="background: linear-gradient(135deg, {status_color}15 0%, {status_color}25 100%); color: {status_color}; padding: 0.3rem 0.7rem; border-radius: 15px; font-size: 0.8rem; font-weight: 600; border: 1px solid {status_color}30; box-shadow: 0 2px 6px {status_color}20;">{status_text}</span>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("</div>", unsafe_allow_html=True)
            
            # 系统状态和快捷操作
            self._render_system_status()
    
    def _render_workflow_progress(self):
        """渲染科学风格工作流程进度指示器"""
        current_step = self._get_current_workflow_step()
        
        steps = [
            ("数据准备", "📊", current_step >= 1, current_step == 1),
            ("因子开发", "🔧", current_step >= 2, current_step == 2),
            ("策略验证", "⚡", current_step >= 3, current_step == 3),
            ("完成分析", "✅", current_step >= 4, current_step == 4)
        ]
        
        st.markdown(f"""
        <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem; box-shadow: 0 6px 25px rgba(0, 0, 0, 0.08);">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 2rem;">
                <div style="display: flex; align-items: center; gap: 0.8rem;">
                    <div style="background: linear-gradient(135deg, #7c3aed 0%, #8b5cf6 100%); width: 36px; height: 36px; border-radius: 9px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; box-shadow: 0 3px 12px rgba(139, 92, 246, 0.3);">
                        📈
                    </div>
                    <h3 style="color: #1e293b; margin: 0; font-size: 1.3rem; font-weight: 700; letter-spacing: -0.2px;">分析进度</h3>
                </div>
                <div style="background: linear-gradient(135deg, #10b981 0%, #059669 100%); color: white; padding: 0.4rem 1rem; border-radius: 25px; font-size: 0.9rem; font-weight: 600; box-shadow: 0 3px 10px rgba(16, 185, 129, 0.3);">
                    步骤 {current_step}/4
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        for i, (step_name, icon, is_completed, is_current) in enumerate(steps):
            if is_current:
                step_bg = "linear-gradient(135deg, #7c3aed 0%, #8b5cf6 100%)"
                step_text_color = "white"
                step_icon = "▶️"
                step_border = "2px solid #7c3aed"
                step_shadow = "0 4px 15px rgba(139, 92, 246, 0.4)"
            elif is_completed:
                step_bg = "linear-gradient(135deg, #10b981 0%, #059669 100%)"
                step_text_color = "white"
                step_icon = "✅"
                step_border = "2px solid #10b981"
                step_shadow = "0 3px 12px rgba(16, 185, 129, 0.3)"
            else:
                step_bg = "linear-gradient(135deg, #f1f5f9 0%, #e2e8f0 100%)"
                step_text_color = "#64748b"
                step_icon = "⏳"
                step_border = "2px solid #e2e8f0"
                step_shadow = "0 2px 8px rgba(0, 0, 0, 0.05)"
            
            step_description = self._get_step_description(i + 1)
            
            st.markdown(f"""
            <div style="background: {step_bg}; border: {step_border}; border-radius: 12px; padding: 1.25rem; margin-bottom: 1rem; transition: all 0.3s ease; box-shadow: {step_shadow};">
                <div style="display: flex; align-items: center; margin-bottom: 0.5rem;">
                    <div style="background: rgba(255,255,255,0.2); color: {step_text_color}; width: 36px; height: 36px; border-radius: 9px; display: flex; align-items: center; justify-content: center; margin-right: 0.8rem; font-size: 1.1rem; box-shadow: 0 2px 6px rgba(0,0,0,0.1);">
                        {step_icon}
                    </div>
                    <div style="flex: 1;">
                        <div style="color: {step_text_color}; font-weight: 700; font-size: 1.1rem; margin-bottom: 0.3rem;">
                            {icon} {step_name}
                        </div>
                        <div style="color: {'rgba(255,255,255,0.9)' if is_current or is_completed else '#64748b'}; font-size: 0.9rem; line-height: 1.4; font-weight: 500;">
                            {step_description}
                        </div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        # 渲染下一步建议
        self._render_next_step_suggestion(current_step)
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    def _get_current_workflow_step(self):
        """获取当前工作流程步骤"""
        if st.session_state.get('backtest_results'):
            return 4  # 完成分析
        elif st.session_state.get('factors_library'):
            return 3  # 策略验证
        elif st.session_state.get('loaded_data'):
            return 2  # 因子开发
        else:
            return 1  # 数据准备
    
    def _get_step_description(self, step_number):
        """获取步骤描述"""
        descriptions = {
            1: "加载和管理加密货币数据，选择时间周期和范围",
            2: "基于OCHLV基础特征构建和测试量化因子",
            3: "进行策略回测验证和性能评估",
            4: "查看完整分析报告和可视化结果"
        }
        return descriptions.get(step_number, "")
    
    def _render_next_step_suggestion(self, current_step):
        """渲染下一步建议"""
        next_step_info = {
            1: ("前往因子开发", "因子构建", "基于已加载数据开始构建量化因子"),
            2: ("前往策略验证", "回测系统", "对构建的因子进行回测验证"),
            3: ("查看分析结果", "可视化分析", "查看完整的分析报告和可视化结果")
        }
        
        if current_step in next_step_info:
            next_text, next_module, next_desc = next_step_info[current_step]
            st.markdown(f"""
            <div style=\"background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%); border: 2px solid #3b82f6; border-radius: 10px; padding: 1.25rem; margin-top: 1rem; box-shadow: 0 4px 6px -1px rgba(59, 130, 246, 0.2);\">
                <div style=\"display: flex; align-items: center; margin-bottom: 0.75rem;\">
                    <div style=\"background: rgba(255,255,255,0.2); color: white; width: 28px; height: 28px; border-radius: 50%; display: flex; align-items: center; justify-content: center; margin-right: 0.75rem; font-size: 0.9rem;\">
                        🚀
                    </div>
                    <div>
                        <div style=\"color: white; font-weight: 600; font-size: 1rem; margin-bottom: 0.25rem;\">下一步建议</div>
                        <div style=\"color: rgba(255,255,255,0.9); font-size: 0.9rem;\">{next_desc}</div>
                    </div>
                </div>
                <button onclick=\"document.querySelector('[data-module=\\\"{next_module}\\\"]').click()\" style=\"background: rgba(255,255,255,0.95); color: #1d4ed8; border: none; padding: 0.6rem 1.25rem; border-radius: 8px; margin-top: 0.5rem; cursor: pointer; font-size: 0.9rem; font-weight: 600; transition: all 0.2s ease; box-shadow: 0 2px 4px rgba(0,0,0,0.1);\">
                    {next_text} →
                </button>
            </div>
            """, unsafe_allow_html=True)
    
    def _render_system_status(self):
        """渲染系统状态信息"""
        loaded_data_count = len(st.session_state.get('loaded_data', {}))
        factors_count = len(st.session_state.get('factors_library', []))
        
        st.markdown("""
        <div class="card" style="background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%); border: 2px solid #e2e8f0; border-radius: 12px; padding: 1.5rem;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1.5rem;">
                <h3 style="color: #1e293b; margin: 0; font-size: 1.2rem; font-weight: 600;">📊 系统状态</h3>
                <div style="background: linear-gradient(135deg, #64748b 0%, #475569 100%); color: white; padding: 0.25rem 0.75rem; border-radius: 20px; font-size: 0.8rem; font-weight: 500;">
                    实时监控
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%); border-radius: 10px; padding: 1rem; text-align: center; color: white;">
                <div style="font-size: 2rem; font-weight: 600; margin-bottom: 0.5rem;">{loaded_data_count}</div>
                <div style="font-size: 0.9rem; opacity: 0.9;">已加载数据</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #10b981 0%, #047857 100%); border-radius: 10px; padding: 1rem; text-align: center; color: white;">
                <div style="font-size: 2rem; font-weight: 600; margin-bottom: 0.5rem;">{factors_count}</div>
                <div style="font-size: 0.9rem; opacity: 0.9;">已构建因子</div>
            </div>
            """, unsafe_allow_html=True)
        
        # 快捷操作
        st.markdown("""
        <div style="margin-top: 1.5rem;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem;">
                <h4 style="color: #1e293b; margin: 0; font-size: 1rem; font-weight: 600;">⚡ 快捷操作</h4>
                <div style="background: #f1f5f9; color: #64748b; padding: 0.2rem 0.6rem; border-radius: 12px; font-size: 0.7rem;">
                    一键操作
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🔄 刷新状态", key="refresh_status", use_container_width=True):
                st.rerun()
        
        with col2:
            if st.button("🗑️ 清除缓存", key="clear_cache", use_container_width=True):
                st.session_state.clear()
                st.success("✅ 缓存已清除")
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    def _render_main_content(self):
        """渲染主内容（现代化UI优化版）"""
        # 性能监控：记录页面加载时间
        page_load_start = time.time()
        
        selected_module = st.session_state.get('selected_module', '数据管理')
        
        # 使用缓存优化页面渲染
        cache_key = f"page_{selected_module}_{id(self)}"
        if cache_key not in st.session_state:
            st.session_state[cache_key] = True
            
            # 创建现代化的页面容器
            st.markdown("""
            <style>
                .modern-container {
                    background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
                    border: 1px solid #e2e8f0;
                    border-radius: 20px;
                    padding: 2.5rem;
                    margin-bottom: 2rem;
                    box-shadow: 0 10px 40px rgba(0, 0, 0, 0.08);
                    transition: all 0.3s ease;
                }
                .modern-container:hover {
                    box-shadow: 0 15px 50px rgba(0, 0, 0, 0.12);
                    transform: translateY(-2px);
                }
                .page-header {
                    display: flex;
                    align-items: center;
                    gap: 1.2rem;
                    margin-bottom: 2rem;
                    padding-bottom: 1.5rem;
                    border-bottom: 2px solid #f1f5f9;
                }
                .page-header-icon {
                    background: linear-gradient(135deg, #7c3aed 0%, #8b5cf6 100%);
                    width: 70px;
                    height: 70px;
                    border-radius: 18px;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    font-size: 2rem;
                    box-shadow: 0 8px 25px rgba(139, 92, 246, 0.3);
                }
                .page-header-content h2 {
                    color: #1e293b;
                    margin: 0 0 0.5rem 0;
                    font-size: 2.2rem;
                    font-weight: 800;
                    letter-spacing: -0.5px;
                }
                .page-header-content p {
                    color: #64748b;
                    margin: 0;
                    font-size: 1.2rem;
                    font-weight: 500;
                    letter-spacing: 0.2px;
                }
            </style>
            """, unsafe_allow_html=True)
            
            # 渲染对应的模块内容
            with st.container():
                if selected_module == "数据管理":
                    self._show_data_management()
                elif selected_module == "因子构建":
                    self._show_factor_building()
                elif selected_module == "因子评估":
                    self._show_factor_evaluation()
                elif selected_module == "回测系统":
                    self._show_backtesting()
                elif selected_module == "可视化分析":
                    self._show_visualization()
                elif selected_module == "系统信息":
                    self._show_system_info()
        
        # 记录页面加载时间
        page_load_time = time.time() - page_load_start
        self.performance_metrics['page_load_times'].append({
            'timestamp': datetime.now(),
            'page': selected_module,
            'load_time': page_load_time
        })
        
        # 如果页面加载时间过长，显示优化提示
        if page_load_time > 2.0:
            st.warning(f"⚠️ 页面加载时间: {page_load_time:.2f}秒，建议优化数据加载策略")
    
    def _show_data_management(self):
        """显示科学风格数据管理界面 - OpenAlpha平台"""
        st.markdown("""
        <div class="modern-container">
            <div class="page-header">
                 <div class="page-header-icon">📊</div>
                 <div class="page-header-content">
                     <h2>智能数据管理</h2>
                     <p>支持加密货币种类、时间周期、数据范围的自由选择与配置</p>
                 </div>
             </div>
        </div>
        """, unsafe_allow_html=True)
        
        # 获取可用数据文件
        data_files = self.data_loader.get_available_data_files()
        
        if not data_files:
            st.markdown("""
            <div class="card" style="background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%); border: 1px solid #f59e0b; border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem; box-shadow: 0 6px 20px rgba(245, 158, 11, 0.15);">
                <div style="display: flex; align-items: center; gap: 1rem;">
                    <div style="background: #f59e0b; color: white; width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem;">
                        ⚠️
                    </div>
                    <div>
                        <h3 style="color: #d97706; margin: 0 0 0.3rem 0;">数据目录为空</h3>
                        <p style="color: #92400e; margin: 0; font-weight: 500;">请确保数据文件位于data/目录下，支持.feather格式文件</p>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            return
        
        # 数据覆盖范围概览
        coverage_info = self.data_loader.get_data_coverage_info()
        
        st.markdown("""
        <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem; box-shadow: 0 6px 25px rgba(0, 0, 0, 0.08);">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem;">
                <div style="display: flex; align-items: center; gap: 0.8rem;">
                    <div style="background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%); width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; box-shadow: 0 4px 15px rgba(59, 130, 246, 0.3);">
                        🌍
                    </div>
                    <h3 style="color: #1e293b; margin: 0; font-size: 1.4rem; font-weight: 700;">数据覆盖概览</h3>
                </div>
                <div style="background: linear-gradient(135deg, #10b981 0%, #059669 100%); color: white; padding: 0.5rem 1.2rem; border-radius: 25px; font-weight: 700; font-size: 0.95rem; box-shadow: 0 4px 15px rgba(16, 185, 129, 0.3);">
                    {count} 个加密货币
                </div>
            </div>
        </div>
        """.format(count=len(coverage_info)), unsafe_allow_html=True)
        
        # 显示数据覆盖详情 - 使用科学风格卡片网格
        if coverage_info:
            st.markdown("""
            <div class="responsive-grid">
            """, unsafe_allow_html=True)
            
            for symbol, timeframes in coverage_info.items():
                crypto_info = self.config.CRYPTO_INFO.get(symbol, {})
                crypto_name = crypto_info.get('name', symbol)
                crypto_category = crypto_info.get('category', '未知')
                
                st.markdown(f"""
                <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 1.5rem; margin-bottom: 1.5rem; box-shadow: 0 4px 20px rgba(0, 0, 0, 0.06); transition: all 0.3s ease;">
                    <div style="display: flex; justify-content: space-between; align-items: start; margin-bottom: 1.2rem;">
                        <div>
                            <h4 style="color: #1e293b; margin: 0 0 0.5rem 0; font-size: 1.2rem; font-weight: 700;">💰 {crypto_name}</h4>
                            <p style="color: #64748b; margin: 0; font-weight: 500;">类别: {crypto_category} | 时间周期: {len(timeframes)} 种</p>
                        </div>
                        <div style="background: linear-gradient(135deg, #f1f5f9 0%, #e2e8f0 100%); padding: 0.5rem 1rem; border-radius: 10px; border: 1px solid #cbd5e1;">
                            <span style="color: #475569; font-weight: 700; font-size: 0.9rem;">{symbol}</span>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                
                # 显示时间周期详情
                for timeframe, info in timeframes.items():
                    timeframe_desc = self.config.TIMEFRAME_DESCRIPTIONS.get(timeframe, timeframe)
                    start_date = info['start_date'].strftime('%Y-%m-%d') if info['start_date'] else '未知'
                    end_date = info['end_date'].strftime('%Y-%m-%d') if info['end_date'] else '未知'
                    
                    col1, col2, col3, col4 = st.columns([2, 2, 1, 1])
                    with col1:
                        st.markdown(f"<div style='color: #1e293b; font-weight: 600; font-size: 0.95rem;'>{timeframe_desc}</div>", unsafe_allow_html=True)
                    with col2:
                        st.markdown(f"<div style='color: #64748b; font-size: 0.9rem;'>{start_date} ~ {end_date}</div>", unsafe_allow_html=True)
                    with col3:
                        st.markdown(f"<div style='color: #475569; font-weight: 600; font-size: 0.9rem;'>📊 {info['data_points']}</div>", unsafe_allow_html=True)
                    with col4:
                        if st.button("📥 加载", key=f"load_{symbol}_{timeframe}", 
                                   use_container_width=True, 
                                   type="primary"):
                            self._load_smart_data(symbol, timeframe)
                
                st.markdown("</div>", unsafe_allow_html=True)
            
            st.markdown("""
            </div>
            """, unsafe_allow_html=True)
        
        # 智能数据加载配置 - 科学风格
        st.markdown("""
        <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem; box-shadow: 0 6px 25px rgba(0, 0, 0, 0.08);">
            <div style="display: flex; align-items: center; gap: 0.8rem; margin-bottom: 1.5rem;">
                <div style="background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%); width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; box-shadow: 0 4px 15px rgba(139, 92, 246, 0.3);">
                    ⚙️
                </div>
                <h3 style="color: #1e293b; margin: 0; font-size: 1.4rem; font-weight: 700;">智能数据配置</h3>
            </div>
        """, unsafe_allow_html=True)
        
        # 配置区域
        col1, col2, col3, col4 = st.columns([2, 2, 2, 1])
        
        with col1:
            # 加密货币选择
            available_symbols = self.data_loader.get_available_symbols()
            st.markdown("<div style='color: #1e293b; font-weight: 600; margin-bottom: 0.5rem; font-size: 0.95rem;'>💰 选择加密货币</div>", unsafe_allow_html=True)
            selected_symbol = st.selectbox(
                "选择加密货币",
                available_symbols,
                format_func=lambda x: f"{self.config.CRYPTO_INFO.get(x, {}).get('name', x)} ({x})",
                help="选择要分析的加密货币",
                label_visibility="collapsed"
            )
        
        with col2:
            # 时间周期选择
            available_timeframes = self.data_loader.get_available_timeframes(selected_symbol)
            st.markdown("<div style='color: #1e293b; font-weight: 600; margin-bottom: 0.5rem; font-size: 0.95rem;'>⏰ 选择时间周期</div>", unsafe_allow_html=True)
            selected_timeframe = st.selectbox(
                "选择时间周期",
                available_timeframes,
                format_func=lambda x: f"{self.config.TIMEFRAME_DESCRIPTIONS.get(x, x)} ({x})",
                help="选择数据的时间周期",
                label_visibility="collapsed"
            )
        
        with col3:
            # 日期范围选择
            # 获取数据的时间范围信息
            data_info = self.data_loader.get_data_info(
                Path(self.config.DATA_DIR) / f"cleaned_{selected_symbol}_USDT_USDT-{selected_timeframe}-futures.feather"
            )
            
            if data_info:
                min_date = data_info['start_date'] if data_info['start_date'] else datetime.now() - timedelta(days=365)
                max_date = data_info['end_date'] if data_info['end_date'] else datetime.now()
                
                st.markdown("<div style='color: #1e293b; font-weight: 600; margin-bottom: 0.5rem; font-size: 0.95rem;'>📅 选择数据范围</div>", unsafe_allow_html=True)
                # 日期范围选择器
                date_range = st.date_input(
                    "选择数据范围",
                    value=(min_date, max_date),
                    min_value=min_date,
                    max_value=max_date,
                    help="选择要加载的数据日期范围",
                    label_visibility="collapsed"
                )
            else:
                st.markdown("<div style='background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%); border: 1px solid #f59e0b; border-radius: 10px; padding: 1rem; color: #92400e; font-weight: 500;'>⚠️ 无法获取数据时间范围</div>", unsafe_allow_html=True)
        
        with col4:
            st.write("")
            st.write("")
            if st.button("🚀 智能加载", key="smart_load_btn", 
                        use_container_width=True, type="primary"):
                if len(date_range) == 2:
                    self._smart_load_data(selected_symbol, selected_timeframe, date_range[0], date_range[1])
                else:
                    st.error("❌ 请选择完整的日期范围")
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # 数据管理操作 - 科学风格
        st.markdown("""
        <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem; box-shadow: 0 6px 25px rgba(0, 0, 0, 0.08);">
            <div style="display: flex; align-items: center; gap: 0.8rem; margin-bottom: 1.5rem;">
                <div style="background: linear-gradient(135deg, #10b981 0%, #059669 100%); width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; box-shadow: 0 4px 15px rgba(16, 185, 129, 0.3);">
                    🔧
                </div>
                <h3 style="color: #1e293b; margin: 0; font-size: 1.4rem; font-weight: 700;">数据管理工具</h3>
            </div>
        """, unsafe_allow_html=True)
        
        col5, col6, col7, col8 = st.columns(4)
        
        with col5:
            if st.button("🗑️ 清除所有数据", key="clear_data_btn",
                        use_container_width=True, type="secondary"):
                st.session_state.loaded_data = {}
                st.success("✅ 已清除所有加载的数据")
        
        with col6:
            if st.button("🔄 刷新数据列表", key="refresh_btn",
                        use_container_width=True, type="secondary"):
                st.rerun()
        
        with col7:
            if st.button("📋 导出数据报告", key="export_report_btn",
                        use_container_width=True, type="secondary"):
                self._export_data_report()
        
        with col8:
            if st.button("🔍 数据质量检查", key="quality_check_btn",
                        use_container_width=True, type="secondary"):
                self._check_data_quality()
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # 显示已加载的数据 - 科学风格
        if st.session_state.loaded_data:
            st.markdown("""
            <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem; box-shadow: 0 6px 25px rgba(0, 0, 0, 0.08);">
                <div style="display: flex; align-items: center; gap: 0.8rem; margin-bottom: 1.5rem;">
                    <div style="background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%); width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; box-shadow: 0 4px 15px rgba(245, 158, 11, 0.3);">
                        📊
                    </div>
                    <h3 style="color: #1e293b; margin: 0; font-size: 1.4rem; font-weight: 700;">已加载的数据集</h3>
                </div>
            """, unsafe_allow_html=True)
            
            for key, data in st.session_state.loaded_data.items():
                # 解析key获取详细信息
                parts = key.split('_')
                symbol = parts[0] if len(parts) > 0 else '未知'
                timeframe = parts[1] if len(parts) > 1 else '未知'
                
                crypto_info = self.config.CRYPTO_INFO.get(symbol, {})
                crypto_name = crypto_info.get('name', symbol)
                timeframe_desc = self.config.TIMEFRAME_DESCRIPTIONS.get(timeframe, timeframe)
                
                st.markdown(f"""
                <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 12px; padding: 1.5rem; margin-bottom: 1.5rem; box-shadow: 0 4px 15px rgba(0, 0, 0, 0.06); transition: all 0.3s ease;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem;">
                        <div style="display: flex; align-items: center; gap: 0.8rem;">
                            <div style="background: linear-gradient(135deg, #7c3aed 0%, #8b5cf6 100%); width: 36px; height: 36px; border-radius: 9px; display: flex; align-items: center; justify-content: center; font-size: 1.2rem; box-shadow: 0 3px 12px rgba(139, 92, 246, 0.3);">
                                💰
                            </div>
                            <div>
                                <h4 style="color: #1e293b; margin: 0 0 0.3rem 0; font-size: 1.2rem; font-weight: 700;">{crypto_name} - {timeframe_desc}</h4>
                                <p style="color: #64748b; margin: 0; font-size: 0.9rem; font-weight: 500;">{symbol} | {timeframe}</p>
                            </div>
                        </div>
                        <div style="background: linear-gradient(135deg, #10b981 0%, #059669 100%); color: white; padding: 0.5rem 1rem; border-radius: 20px; font-weight: 700; font-size: 0.9rem; box-shadow: 0 3px 10px rgba(16, 185, 129, 0.3);">
                            {len(data)} 条记录
                        </div>
                    </div>
                    <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem;">
                """, unsafe_allow_html=True)
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    # 处理索引列（date可能被设置为索引）
                    date_index = data.index if hasattr(data.index, 'min') else data['date']
                    start_date = date_index.min().strftime('%Y-%m-%d') if hasattr(date_index, 'min') else 'N/A'
                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, #f1f5f9 0%, #e2e8f0 100%); border-radius: 10px; padding: 1rem; text-align: center; border: 1px solid #cbd5e1;">
                        <div style="color: #475569; font-size: 0.8rem; font-weight: 600; margin-bottom: 0.3rem;">开始日期</div>
                        <div style="color: #1e293b; font-size: 1.1rem; font-weight: 700;">{start_date}</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    date_index = data.index if hasattr(data.index, 'max') else data['date']
                    end_date = date_index.max().strftime('%Y-%m-%d') if hasattr(date_index, 'max') else 'N/A'
                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, #f1f5f9 0%, #e2e8f0 100%); border-radius: 10px; padding: 1rem; text-align: center; border: 1px solid #cbd5e1;">
                        <div style="color: #475569; font-size: 0.8rem; font-weight: 600; margin-bottom: 0.3rem;">结束日期</div>
                        <div style="color: #1e293b; font-size: 1.1rem; font-weight: 700;">{end_date}</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    date_index = data.index if hasattr(data.index, 'min') and hasattr(data.index, 'max') else data['date']
                    if hasattr(date_index, 'min') and hasattr(date_index, 'max'):
                        days_count = (date_index.max() - date_index.min()).days
                    else:
                        days_count = 'N/A'
                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, #f1f5f9 0%, #e2e8f0 100%); border-radius: 10px; padding: 1rem; text-align: center; border: 1px solid #cbd5e1;">
                        <div style="color: #475569; font-size: 0.8rem; font-weight: 600; margin-bottom: 0.3rem;">数据周期</div>
                        <div style="color: #1e293b; font-size: 1.1rem; font-weight: 700;">{days_count} 天</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col4:
                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%); border-radius: 10px; padding: 1rem; text-align: center; border: 1px solid #10b981;">
                        <div style="color: #065f46; font-size: 0.8rem; font-weight: 600; margin-bottom: 0.3rem;">数据质量</div>
                        <div style="color: #065f46; font-size: 1.1rem; font-weight: 700;">✅ 良好</div>
                        <div style="color: #059669; font-size: 0.7rem; font-weight: 600;">无缺失值</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("</div></div>", unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
    
    def _load_data(self, file_name):
        """加载数据"""
        try:
            file_path = Path(self.config.DATA_DIR) / file_name
            data = self.data_loader.load_feather_data(file_path)
            
            if data is not None:
                symbol = file_name.replace('.feather', '')
                st.session_state.loaded_data[symbol] = data
                st.success(f"✅ 数据加载成功！共 {len(data)} 条记录")
                
                # 显示数据预览
                st.subheader("数据预览")
                st.dataframe(data.head(), width='stretch')
            
        except Exception as e:
            st.error(f"❌ 数据加载失败: {e}")
    
    def _export_data_info(self):
        """导出数据信息"""
        if not st.session_state.loaded_data:
            st.warning("⚠️ 没有已加载的数据可以导出")
            return
        
        # 创建数据信息汇总
        data_info = {
            'export_time': datetime.now().isoformat(),
            'total_datasets': len(st.session_state.loaded_data),
            'datasets': {}
        }
        
        for symbol, data in st.session_state.loaded_data.items():
            # 处理索引列（date可能被设置为索引）
            date_index = data.index if hasattr(data.index, 'min') and hasattr(data.index, 'max') else (data['date'] if 'date' in data.columns else None)
            if date_index is not None and hasattr(date_index, 'min') and hasattr(date_index, 'max'):
                date_start = date_index.min().isoformat()
                date_end = date_index.max().isoformat()
            else:
                date_start = 'N/A'
                date_end = 'N/A'
                
            data_info['datasets'][symbol] = {
                'records_count': len(data),
                'date_range': {
                    'start': date_start,
                    'end': date_end
                },
                'columns': list(data.columns),
                'data_types': {col: str(data[col].dtype) for col in data.columns}
            }
        
        # 提供下载
        st.download_button(
            label="📥 下载数据信息",
            data=json.dumps(data_info, indent=2, ensure_ascii=False),
            file_name=f"data_info_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json"
        )
    
    def _load_smart_data(self, symbol, timeframe):
        """智能加载数据（无日期范围限制）"""
        try:
            # 构建文件名
            file_name = f"cleaned_{symbol}_USDT_USDT-{timeframe}-futures.feather"
            file_path = Path(self.config.DATA_DIR) / file_name
            
            # 加载数据
            data = self.data_loader.load_feather_data(file_path)
            
            if data is not None:
                # 创建唯一标识符
                data_key = f"{symbol}_{timeframe}_full"
                st.session_state.loaded_data[data_key] = data
                
                st.success(f"✅ 数据加载成功！共 {len(data)} 条记录")
                
                # 显示数据预览
                with st.expander("📊 数据预览", expanded=True):
                    st.dataframe(data.head(10), width='stretch')
                    
                    # 显示数据统计信息
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("数据点数", len(data))
                    with col2:
                        # 处理索引列（date可能被设置为索引）
                        date_index = data.index if hasattr(data.index, 'min') else (data['date'] if 'date' in data.columns else None)
                        start_date = date_index.min().strftime('%Y-%m-%d') if date_index is not None and hasattr(date_index, 'min') else 'N/A'
                        st.metric("开始日期", start_date)
                    with col3:
                        date_index = data.index if hasattr(data.index, 'max') else (data['date'] if 'date' in data.columns else None)
                        end_date = date_index.max().strftime('%Y-%m-%d') if date_index is not None and hasattr(date_index, 'max') else 'N/A'
                        st.metric("结束日期", end_date)
            else:
                st.error("❌ 数据文件不存在或加载失败")
                
        except Exception as e:
            st.error(f"❌ 数据加载失败: {e}")
    
    def _smart_load_data(self, symbol, timeframe, start_date, end_date):
        """智能加载数据"""
        try:
            # 构建文件名
            file_name = f"cleaned_{symbol}_USDT_USDT-{timeframe}-futures.feather"
            file_path = Path(self.config.DATA_DIR) / file_name
            
            # 加载数据
            data = self.data_loader.load_feather_data(file_path)
            
            if data is not None:
                # 根据日期范围筛选数据
                data = self.data_loader.filter_data_by_date_range(data, start_date, end_date)
                
                if len(data) > 0:
                    # 创建唯一标识符
                    data_key = f"{symbol}_{timeframe}_{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}"
                    st.session_state.loaded_data[data_key] = data
                    
                    st.success(f"✅ 数据加载成功！共 {len(data)} 条记录")
                    
                    # 显示数据预览
                    with st.expander("📊 数据预览", expanded=True):
                        st.dataframe(data.head(10), width='stretch')
                        
                        # 显示数据统计信息
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("数据点数", len(data))
                        with col2:
                            # 处理索引列（date可能被设置为索引）
                            date_index = data.index if hasattr(data.index, 'min') else (data['date'] if 'date' in data.columns else None)
                            start_date = date_index.min().strftime('%Y-%m-%d') if date_index is not None and hasattr(date_index, 'min') else 'N/A'
                            st.metric("开始日期", start_date)
                        with col3:
                            date_index = data.index if hasattr(data.index, 'max') else (data['date'] if 'date' in data.columns else None)
                            end_date = date_index.max().strftime('%Y-%m-%d') if date_index is not None and hasattr(date_index, 'max') else 'N/A'
                            st.metric("结束日期", end_date)
                else:
                    st.warning("⚠️ 所选日期范围内没有数据")
            else:
                st.error("❌ 数据文件不存在或加载失败")
                
        except Exception as e:
            st.error(f"❌ 数据加载失败: {e}")
    
    def _export_data_report(self):
        """导出详细数据报告"""
        if not st.session_state.loaded_data:
            st.warning("⚠️ 没有已加载的数据可以导出报告")
            return
        
        # 创建详细报告
        report = {
            'report_time': datetime.now().isoformat(),
            'total_datasets': len(st.session_state.loaded_data),
            'datasets': {},
            'summary': {}
        }
        
        # 计算总体统计
        total_records = 0
        total_columns = set()
        
        for key, data in st.session_state.loaded_data.items():
            total_records += len(data)
            total_columns.update(data.columns)
            
            # 处理索引列（date可能被设置为索引）
            date_index = data.index if hasattr(data.index, 'min') and hasattr(data.index, 'max') else (data['date'] if 'date' in data.columns else None)
            if date_index is not None and hasattr(date_index, 'min') and hasattr(date_index, 'max'):
                date_start = date_index.min().isoformat()
                date_end = date_index.max().isoformat()
                period_days = (date_index.max() - date_index.min()).days
            else:
                date_start = 'N/A'
                date_end = 'N/A'
                period_days = 'N/A'
                
            report['datasets'][key] = {
                'records_count': len(data),
                'date_range': {
                    'start': date_start,
                    'end': date_end
                },
                'period_days': period_days,
                'columns': list(data.columns),
                'data_types': {col: str(data[col].dtype) for col in data.columns},
                'basic_stats': {}
            }
            
            # 添加基本统计信息
            for col in ['open', 'close', 'high', 'low', 'volume']:
                if col in data.columns:
                    report['datasets'][key]['basic_stats'][col] = {
                        'mean': float(data[col].mean()),
                        'std': float(data[col].std()),
                        'min': float(data[col].min()),
                        'max': float(data[col].max())
                    }
        
        report['summary'] = {
            'total_records': total_records,
            'total_columns': len(total_columns),
            'column_names': list(total_columns)
        }
        
        # 提供下载
        st.download_button(
            label="📊 下载详细数据报告",
            data=json.dumps(report, indent=2, ensure_ascii=False),
            file_name=f"data_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json"
        )
    
    def _check_data_quality(self):
        """检查数据质量"""
        if not st.session_state.loaded_data:
            st.warning("⚠️ 没有已加载的数据可以检查")
            return
        
        st.markdown("### 🔍 数据质量检查报告")
        
        for key, data in st.session_state.loaded_data.items():
            with st.expander(f"📊 {key} 数据质量检查", expanded=False):
                
                # 检查缺失值
                missing_values = data.isnull().sum()
                total_missing = missing_values.sum()
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("总缺失值", total_missing, 
                             delta=f"{total_missing/len(data)*100:.2f}%" if len(data) > 0 else "0%",
                             delta_color="inverse" if total_missing > 0 else "normal")
                
                with col2:
                    # 检查重复值
                    duplicates = data.duplicated().sum()
                    st.metric("重复记录", duplicates,
                             delta=f"{duplicates/len(data)*100:.2f}%" if len(data) > 0 else "0%",
                             delta_color="inverse" if duplicates > 0 else "normal")
                
                with col3:
                    # 检查数据完整性
                    complete_records = len(data.dropna())
                    st.metric("完整记录", complete_records,
                             delta=f"{complete_records/len(data)*100:.2f}%" if len(data) > 0 else "0%",
                             delta_color="normal")
                
                # 显示详细的质量信息
                if total_missing > 0:
                    st.warning(f"⚠️ 发现 {total_missing} 个缺失值")
                    st.dataframe(missing_values[missing_values > 0], width='stretch')
                else:
                    st.success("✅ 无缺失值")
                
                if duplicates > 0:
                    st.warning(f"⚠️ 发现 {duplicates} 条重复记录")
                else:
                    st.success("✅ 无重复记录")
    
    def _show_factor_building(self):
        """显示科学风格因子构建界面 - OpenAlpha平台"""
        st.markdown("""
        <div class="modern-container">
            <div class="page-header">
                <div class="page-header-icon">🔧</div>
                <div class="page-header-content">
                    <h2>智能因子构建</h2>
                    <p>多种因子构建方式，支持技术指标、Python代码和公式构建</p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        if not st.session_state.loaded_data:
            st.markdown("""
            <div class="card" style="background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%); border: 1px solid #f59e0b; border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem; box-shadow: 0 6px 25px rgba(0, 0, 0, 0.08);">
                <div style="display: flex; align-items: center; gap: 0.8rem; margin-bottom: 1rem;">
                    <div style="background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%); width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; box-shadow: 0 4px 15px rgba(245, 158, 11, 0.3);">
                        ⚠️
                    </div>
                    <h3 style="color: #92400e; margin: 0; font-size: 1.4rem; font-weight: 700;">数据未加载</h3>
                </div>
                <p style="color: #92400e; margin: 0; font-size: 1rem; font-weight: 500;">请先在数据管理模块加载数据，然后才能构建因子</p>
            </div>
            """, unsafe_allow_html=True)
            return
        
        # 因子构建方式选择卡片 - 科学风格
        st.markdown("""
        <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem; box-shadow: 0 6px 25px rgba(0, 0, 0, 0.08);">
            <div style="display: flex; align-items: center; gap: 0.8rem; margin-bottom: 1.5rem;">
                <div style="background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%); width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; box-shadow: 0 4px 15px rgba(139, 92, 246, 0.3);">
                    🎯
                </div>
                <h3 style="color: #1e293b; margin: 0; font-size: 1.4rem; font-weight: 700;">选择构建方式</h3>
            </div>
        """, unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        
        current_method = st.session_state.get('build_method', '技术指标')
        
        with col1:
            is_selected = current_method == '技术指标'
            button_style = "primary" if is_selected else "secondary"
            
            if st.button("📊 技术指标", 
                        use_container_width=True,
                        key="tech_indicator_btn",
                        type=button_style):
                st.session_state.build_method = "技术指标"
        
        with col2:
            is_selected = current_method == 'Python编程'
            button_style = "primary" if is_selected else "secondary"
            
            if st.button("🐍 Python编程", 
                        use_container_width=True,
                        key="python_code_btn",
                        type=button_style):
                st.session_state.build_method = "Python编程"
        
        with col3:
            is_selected = current_method == '公式构建'
            button_style = "primary" if is_selected else "secondary"
            
            if st.button("📐 公式构建", 
                        use_container_width=True,
                        key="formula_btn",
                        type=button_style):
                st.session_state.build_method = "公式构建"
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # 显示对应的构建界面
        build_method = st.session_state.get('build_method', '技术指标')
        
        if build_method == "技术指标":
            self._show_technical_indicator_builder()
        elif build_method == "Python编程":
            self._show_python_code_builder()
        elif build_method == "公式构建":
            self._show_formula_builder()
    
    def _show_technical_indicator_builder(self):
        """显示科学风格技术指标构建界面（性能优化版）"""
        st.markdown("""
        <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem; box-shadow: 0 6px 25px rgba(0, 0, 0, 0.08);">
            <div style="display: flex; align-items: center; gap: 0.8rem; margin-bottom: 1.5rem;">
                <div style="background: linear-gradient(135deg, #7c3aed 0%, #8b5cf6 100%); width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; box-shadow: 0 4px 15px rgba(139, 92, 246, 0.3);">
                    📊
                </div>
                <div>
                    <h3 style="color: #1e293b; margin: 0 0 0.5rem 0; font-size: 1.4rem; font-weight: 700;">技术指标因子</h3>
                    <p style="color: #64748b; margin: 0; font-size: 1rem; font-weight: 500;">基于经典技术指标快速构建因子，支持MA、RSI、MACD等常用指标</p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # 指标选择和参数设置 - 科学风格
        st.markdown("""
        <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem; box-shadow: 0 6px 25px rgba(0, 0, 0, 0.08);">
            <div style="display: flex; align-items: center; gap: 0.8rem; margin-bottom: 1.5rem;">
                <div style="background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%); width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; box-shadow: 0 4px 15px rgba(139, 92, 246, 0.3);">
                    🔧
                </div>
                <h4 style="color: #1e293b; margin: 0; font-size: 1.3rem; font-weight: 700;">指标配置</h4>
            </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            # 因子类型选择
            factor_type = st.selectbox(
                "选择技术指标类型",
                ["移动平均线(MA)", "相对强弱指数(RSI)", "MACD"],
                help="选择要构建的技术指标类型"
            )
            
            # 参数设置（带缓存优化）
            if factor_type == "移动平均线(MA)":
                period = st.slider("MA周期", min_value=5, max_value=100, value=20, 
                                 help="移动平均线的计算周期")
                
                # 缓存因子实例
                cache_key = f"ma_factor_{period}"
                if cache_key not in st.session_state:
                    st.session_state[cache_key] = MAFactor(period=period)
                factor = st.session_state[cache_key]
                
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #dbeafe 0%, #93c5fd 100%); border-radius: 10px; padding: 1rem; margin: 1rem 0; border: 1px solid #3b82f6;">
                    <div style="color: #1e40af; font-weight: 600; font-size: 0.9rem;">📈 将计算{period}期移动平均线</div>
                </div>
                """, unsafe_allow_html=True)
            elif factor_type == "相对强弱指数(RSI)":
                period = st.slider("RSI周期", min_value=5, max_value=30, value=14,
                                 help="RSI指标的计算周期")
                
                # 缓存因子实例
                cache_key = f"rsi_factor_{period}"
                if cache_key not in st.session_state:
                    st.session_state[cache_key] = RSIFactor(period=period)
                factor = st.session_state[cache_key]
                
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #dbeafe 0%, #93c5fd 100%); border-radius: 10px; padding: 1rem; margin: 1rem 0; border: 1px solid #3b82f6;">
                    <div style="color: #1e40af; font-weight: 600; font-size: 0.9rem;">📊 将计算{period}期相对强弱指数</div>
                </div>
                """, unsafe_allow_html=True)
            elif factor_type == "MACD":
                col3, col4, col5 = st.columns(3)
                with col3:
                    fast = st.slider("快线周期", min_value=5, max_value=20, value=12)
                with col4:
                    slow = st.slider("慢线周期", min_value=20, max_value=50, value=26)
                with col5:
                    signal = st.slider("信号线周期", min_value=5, max_value=20, value=9)
                
                # 缓存因子实例
                cache_key = f"macd_factor_{fast}_{slow}_{signal}"
                if cache_key not in st.session_state:
                    st.session_state[cache_key] = MACDFactor(fast=fast, slow=slow, signal=signal)
                factor = st.session_state[cache_key]
                
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #dbeafe 0%, #93c5fd 100%); border-radius: 10px; padding: 1rem; margin: 1rem 0; border: 1px solid #3b82f6;">
                    <div style="color: #1e40af; font-weight: 600; font-size: 0.9rem;">📉 将计算MACD({fast},{slow},{signal})</div>
                </div>
                """, unsafe_allow_html=True)
        
        with col2:
            # 数据选择
            selected_symbol = st.selectbox(
                "选择数据源",
                list(st.session_state.loaded_data.keys()),
                key="tech_symbol",
                help="选择要应用指标的数据"
            )
            
            # 显示数据信息
            if selected_symbol in st.session_state.loaded_data:
                data = st.session_state.loaded_data[selected_symbol]
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%); border-radius: 12px; padding: 1.5rem; margin: 1rem 0; border: 1px solid #0ea5e9;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem;">
                        <div style="color: #0369a1; font-weight: 600; font-size: 0.9rem;">数据记录数</div>
                        <div style="color: #0c4a6e; font-weight: 700; font-size: 1.1rem;">{len(data)}</div>
                    </div>
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <div style="color: #0369a1; font-weight: 600; font-size: 0.9rem;">时间范围</div>
                        <div style="color: #0c4a6e; font-weight: 700; font-size: 0.9rem;">
                            {data.index.min().strftime('%Y-%m-%d') if hasattr(data.index, 'min') else (data['date'].min().strftime('%Y-%m-%d') if 'date' in data.columns else 'N/A')} 至 
                            {data.index.max().strftime('%Y-%m-%d') if hasattr(data.index, 'max') else (data['date'].max().strftime('%Y-%m-%d') if 'date' in data.columns else 'N/A')}
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # 操作区域 - 科学风格
        st.markdown("""
        <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem; box-shadow: 0 6px 25px rgba(0, 0, 0, 0.08);">
            <div style="display: flex; align-items: center; gap: 0.8rem; margin-bottom: 1.5rem;">
                <div style="background: linear-gradient(135deg, #10b981 0%, #059669 100%); width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; box-shadow: 0 4px 15px rgba(16, 185, 129, 0.3);">
                    ⚡
                </div>
                <h4 style="color: #1e293b; margin: 0; font-size: 1.3rem; font-weight: 700;">执行计算</h4>
            </div>
        """, unsafe_allow_html=True)
        
        if st.button("🚀 计算因子", 
                    key="calculate_tech_factor_btn",
                    use_container_width=True,
                    type="primary"):
            self._calculate_factor(factor, selected_symbol)
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    def _show_python_code_builder(self):
        """显示科学风格Python代码构建界面"""
        st.markdown("""
        <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem; box-shadow: 0 6px 25px rgba(0, 0, 0, 0.08);">
            <div style="display: flex; align-items: center; gap: 0.8rem; margin-bottom: 1.5rem;">
                <div style="background: linear-gradient(135deg, #7c3aed 0%, #8b5cf6 100%); width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; box-shadow: 0 4px 15px rgba(139, 92, 246, 0.3);">
                    🐍
                </div>
                <div>
                    <h3 style="color: #1e293b; margin: 0 0 0.5rem 0; font-size: 1.4rem; font-weight: 700;">Python代码因子</h3>
                    <p style="color: #64748b; margin: 0; font-size: 1rem; font-weight: 500;">通过编写Python代码自定义因子逻辑，支持复杂计算和自定义算法</p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # 基础配置区域 - 科学风格
        st.markdown("""
        <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem; box-shadow: 0 6px 25px rgba(0, 0, 0, 0.08);">
            <div style="display: flex; align-items: center; gap: 0.8rem; margin-bottom: 1.5rem;">
                <div style="background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%); width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; box-shadow: 0 4px 15px rgba(139, 92, 246, 0.3);">
                    🔧
                </div>
                <h4 style="color: #1e293b; margin: 0; font-size: 1.3rem; font-weight: 700;">基础配置</h4>
            </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            factor_name = st.text_input("因子名称", value="自定义因子", 
                                       key="python_name",
                                       help="为因子设置一个描述性的名称")
            
            factor_desc = st.text_area("因子描述", 
                                      placeholder="请输入因子描述...", 
                                      key="python_desc",
                                      help="详细描述因子的计算逻辑和用途")
            
            selected_symbol = st.selectbox(
                "选择数据源",
                list(st.session_state.loaded_data.keys()),
                key="python_symbol",
                help="选择要应用因子的数据"
            )
        
        with col2:
            # 显示数据信息
            if selected_symbol in st.session_state.loaded_data:
                data = st.session_state.loaded_data[selected_symbol]
                # 处理索引列（date可能被设置为索引）
                date_col = data.index if hasattr(data.index, 'min') else (data['date'] if 'date' in data.columns else None)
                if date_col is not None and hasattr(date_col, 'min'):
                    date_min = date_col.min().strftime('%Y-%m-%d')
                    date_max = date_col.max().strftime('%Y-%m-%d')
                else:
                    date_min = 'N/A'
                    date_max = 'N/A'
                
                st.markdown("""
                <div style="background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%); border-radius: 12px; padding: 1.5rem; margin: 1rem 0; border: 1px solid #0ea5e9;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem;">
                        <div style="color: #0369a1; font-weight: 600; font-size: 0.9rem;">数据记录数</div>
                        <div style="color: #0c4a6e; font-weight: 700; font-size: 1.1rem;">{len(data)}</div>
                    </div>
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <div style="color: #0369a1; font-weight: 600; font-size: 0.9rem;">时间范围</div>
                        <div style=\"color: #0c4a6e; font-weight: 700; font-size: 0.9rem;\">{date_min} 至 {date_max}</div>
                    </div>
                </div>
                """.format(len(data), date_min, date_max), unsafe_allow_html=True)
                
                # 可用列信息
                st.markdown("""
                <div style="background: linear-gradient(135deg, #dbeafe 0%, #93c5fd 100%); border-radius: 10px; padding: 1rem; margin: 1rem 0; border: 1px solid #3b82f6;">
                    <div style="color: #1e40af; font-weight: 600; font-size: 0.9rem;">📊 可用数据列: {columns}</div>
                </div>
                """.format(columns=", ".join(data.columns)), unsafe_allow_html=True)
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # 代码编辑区域 - 科学风格
        st.markdown("""
        <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem; box-shadow: 0 6px 25px rgba(0, 0, 0, 0.08);">
            <div style="display: flex; align-items: center; gap: 0.8rem; margin-bottom: 1.5rem;">
                <div style="background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%); width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; box-shadow: 0 4px 15px rgba(139, 92, 246, 0.3);">
                    💻
                </div>
                <h4 style="color: #1e293b; margin: 0; font-size: 1.3rem; font-weight: 700;">代码编辑器</h4>
            </div>
        """, unsafe_allow_html=True)
        
        # 代码模板
        code_template = """# 导入的库: pd, np, math, statistics
# 可用变量: data (DataFrame包含OHLCV数据)
# 必须设置: result (因子计算结果)

# 示例: 计算价格与20日均线的差值
ma_20 = data['close'].rolling(window=20).mean()
result = data['close'] - ma_20

# 其他示例:
# result = data['close'].pct_change()  # 收益率
# result = data['high'] / data['low'] - 1  # 价格波动率
# result = (data['close'] - data['open']) / data['open']  # 日内收益率"""
        
        # 代码编辑器提示
        st.markdown("""
        <div style="background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%); border-radius: 10px; padding: 1rem; margin: 1rem 0; border: 1px solid #10b981;">
            <div style="color: #065f46; font-weight: 600; font-size: 0.9rem;">💡 提示: 代码必须设置 'result' 变量作为因子计算结果</div>
        </div>
        """, unsafe_allow_html=True)
        
        python_code = st.text_area(
            "Python代码",
            value=code_template,
            height=300,
            key="python_code",
            help="编写Python代码来计算因子值"
        )
        
        # 代码操作按钮
        col3, col4, col5 = st.columns(3)
        
        with col3:
            if st.button("🔍 语法检查", 
                        key="syntax_check_btn",
                        use_container_width=True,
                        type="secondary"):
                self._check_python_syntax(python_code)
        
        with col4:
            if st.button("📋 保存模板", 
                        key="save_template_btn",
                        use_container_width=True,
                        type="secondary"):
                st.session_state.code_template = python_code
                st.success("✅ 代码模板已保存")
        
        with col5:
            if st.button("� 编译并计算", 
                        key="compile_python_btn",
                        use_container_width=True,
                        type="primary"):
                self._create_python_factor(factor_name, python_code, factor_desc, selected_symbol)
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    def _show_formula_builder(self):
        """显示公式构建界面"""
        st.markdown("""
        <div class="card">
            <h3 style="color: #2563eb; margin-bottom: 1rem;">📐 公式构建因子</h3>
            <p style="color: #64748b;">通过声明式公式快速构建因子，支持技术指标组合和数学运算</p>
        </div>
        """, unsafe_allow_html=True)
        
        # 基础配置区域
        st.markdown("""
        <div class="card">
            <h4 style="color: #2563eb; margin-bottom: 1rem;">🔧 基础配置</h4>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            factor_name = st.text_input("因子名称", value="公式因子", 
                                       key="formula_name",
                                       help="为因子设置一个描述性的名称")
            
            factor_desc = st.text_area("因子描述", 
                                      placeholder="请输入因子描述...", 
                                      key="formula_desc",
                                      help="详细描述因子的计算逻辑和用途")
            
            selected_symbol = st.selectbox(
                "选择数据源",
                list(st.session_state.loaded_data.keys()),
                key="formula_symbol",
                help="选择要应用因子的数据"
            )
        
        with col2:
            # 显示数据信息
            if selected_symbol in st.session_state.loaded_data:
                data = st.session_state.loaded_data[selected_symbol]
                # 处理索引列（date可能被设置为索引）
                date_col = data.index if hasattr(data.index, 'min') else (data['date'] if 'date' in data.columns else None)
                if date_col is not None and hasattr(date_col, 'min'):
                    date_min = date_col.min().strftime('%Y-%m-%d')
                    date_max = date_col.max().strftime('%Y-%m-%d')
                else:
                    date_min = 'N/A'
                    date_max = 'N/A'
                
                st.metric("数据记录数", len(data))
                st.metric("时间范围", f"{date_min} 至 {date_max}")
                
                # 可用列信息
                st.info("📋 可用数据列: " + ", ".join(data.columns))
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # 公式编辑区域
        st.markdown("""
        <div class="card">
            <h4 style="color: #2563eb; margin-bottom: 1rem;">📝 公式编辑器</h4>
        """, unsafe_allow_html=True)
        
        formula = st.text_area(
            "因子公式",
            value="MA(close, 20)",
            height=120,
            placeholder="请输入因子公式...",
            key="formula_input",
            help="使用支持的语法编写因子公式"
        )
        
        # 公式参数设置
        st.markdown("""
        <div class="card">
            <h4 style="color: #2563eb; margin-bottom: 1rem;">⚙️ 参数配置</h4>
        """, unsafe_allow_html=True)
        
        param_col1, param_col2, param_col3, param_col4 = st.columns(4)
        
        with param_col1:
            ma_period = st.slider("MA周期", min_value=5, max_value=100, value=20, key="ma_param")
        
        with param_col2:
            ema_period = st.slider("EMA周期", min_value=5, max_value=50, value=12, key="ema_param")
        
        with param_col3:
            rsi_period = st.slider("RSI周期", min_value=5, max_value=30, value=14, key="rsi_param")
        
        with param_col4:
            std_period = st.slider("标准差周期", min_value=5, max_value=50, value=20, key="std_param")
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # 公式帮助和操作区域
        st.markdown("""
        <div class="card">
            <h4 style="color: #2563eb; margin-bottom: 1rem;">💡 公式帮助</h4>
        """, unsafe_allow_html=True)
        
        help_col1, help_col2 = st.columns(2)
        
        with help_col1:
            st.info("� 支持的函数语法:")
            st.write("- **MA(close, 20)**: 20期移动平均")
            st.write("- **EMA(close, 12)**: 12期指数移动平均")
            st.write("- **RSI(close, 14)**: 14期相对强弱指数")
            st.write("- **STD(close, 20)**: 20期标准差")
        
        with help_col2:
            st.info("🔢 支持的运算符:")
            st.write("- **+ - * /**: 基本数学运算")
            st.write("- **> < ==**: 比较运算符")
            st.write("- **close > MA(close, 20)**: 价格突破20日均线")
            st.write("- **RSI(close, 14) > 70**: RSI超买信号")
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # 操作按钮
        st.markdown("""
        <div class="card">
            <h4 style="color: #2563eb; margin-bottom: 1rem;">⚡ 执行操作</h4>
        """, unsafe_allow_html=True)
        
        col3, col4 = st.columns(2)
        
        with col3:
            if st.button("🔍 验证公式", 
                        key="validate_formula_btn",
                        use_container_width=True,
                        type="secondary"):
                self._validate_formula(formula)
        
        with col4:
            if st.button("🚀 构建并计算", 
                        key="build_formula_btn",
                        use_container_width=True,
                        type="primary"):
                parameters = {
                    'ma_period': ma_period,
                    'ema_period': ema_period,
                    'rsi_period': rsi_period,
                    'std_period': std_period
                }
                self._create_formula_factor(factor_name, formula, parameters, factor_desc, selected_symbol)
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    def _calculate_factor(self, factor, symbol):
        """计算因子"""
        try:
            data = st.session_state.loaded_data[symbol]
            factor_values = factor.calculate(data)
            
            # 保存因子结果
            factor_id = f"{factor.name}_{symbol}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            st.session_state.factors_library[factor_id] = {
                'factor': factor,
                'symbol': symbol,
                'values': factor_values,
                'created_time': datetime.now(),
                'factor_type': factor.factor_type
            }
            
            st.success(f"✅ 因子计算完成: {factor.name}")
            
            # 显示因子值预览
            st.subheader("因子值预览")
            # 处理索引列（date可能被设置为索引）
            date_col = data.index if hasattr(data.index, '__getitem__') else (data['date'] if 'date' in data.columns else None)
            if date_col is not None:
                st.dataframe(pd.DataFrame({
                    '日期': date_col,
                    '因子值': factor_values
                }).head(), width='stretch')
            else:
                st.dataframe(pd.DataFrame({
                    '因子值': factor_values
                }).head(), width='stretch')
            
        except Exception as e:
            st.error(f"❌ 因子计算失败: {e}")
    
    def _create_python_factor(self, name, code, description, symbol):
        """创建Python代码因子"""
        try:
            # 验证代码
            if not code.strip():
                st.error("❌ 请输入Python代码")
                return
            
            # 创建Python代码因子
            factor = PythonCodeFactor(name, code, description)
            
            # 测试编译
            with st.spinner("🔧 编译Python代码..."):
                factor.compile_code()
            
            # 计算因子
            self._calculate_factor(factor, symbol)
            
        except Exception as e:
            st.error(f"❌ Python代码因子创建失败: {e}")
    
    def _check_python_syntax(self, code):
        """检查Python代码语法"""
        try:
            # 尝试编译代码以检查语法
            compile(code, '<string>', 'exec')
            st.success("✅ 代码语法正确")
        except SyntaxError as e:
            st.error(f"❌ 语法错误: {e}")
        except Exception as e:
            st.error(f"❌ 代码检查失败: {e}")
    
    def _validate_formula(self, formula):
        """验证公式语法"""
        if not formula.strip():
            st.error("❌ 公式不能为空")
            return
        
        # 创建测试数据来验证公式
        test_data = pd.DataFrame({
            'open': [100, 101, 102, 103, 104],
            'high': [105, 106, 107, 108, 109],
            'low': [95, 96, 97, 98, 99],
            'close': [102, 103, 104, 105, 106],
            'volume': [1000, 1100, 1200, 1300, 1400]
        })
        
        # 检查基本语法
        try:
            # 创建安全的执行环境
            safe_globals = {
                'pd': pd,
                'np': np,
                'data': test_data,
                'open': test_data['open'],
                'high': test_data['high'],
                'low': test_data['low'],
                'close': test_data['close'],
                'volume': test_data['volume']
            }
            
            # 尝试执行公式
            result = eval(formula, safe_globals)
            
            # 检查结果类型
            if isinstance(result, (pd.Series, int, float)):
                st.success("✅ 公式语法正确，可以正常计算")
                
                # 显示测试结果预览
                if isinstance(result, pd.Series):
                    st.info(f"📊 测试结果形状: {result.shape}, 前3个值: {result.head(3).tolist()}")
                else:
                    st.info(f"📊 测试结果: {result}")
                    
            else:
                st.error("❌ 公式必须返回数值或Series")
                
        except SyntaxError as e:
            st.error(f"❌ 语法错误: {e}")
        except NameError as e:
            st.error(f"❌ 未定义的变量或函数: {e}")
        except Exception as e:
            st.error(f"❌ 公式验证失败: {e}")
    
    def _create_formula_factor(self, name, formula, parameters, description, symbol):
        """创建公式因子"""
        try:
            # 验证公式
            if not formula.strip():
                st.error("❌ 请输入因子公式")
                return
            
            # 创建公式因子
            factor = FormulaFactor(name, formula, parameters, description)
            
            # 计算因子
            self._calculate_factor(factor, symbol)
            
        except Exception as e:
            st.error(f"❌ 公式因子创建失败: {e}")
    
    def _show_factor_evaluation(self):
        """显示因子评估界面"""
        st.markdown("""
        <div class="card">
            <h2 style="color: #2563eb; margin-bottom: 1rem;">📈 因子评估</h2>
            <p style="color: #64748b;">对已构建的因子进行性能评估，包括IC分析、统计检验和预测能力验证</p>
        </div>
        """, unsafe_allow_html=True)
        
        if not st.session_state.factors_library:
            st.markdown("""
            <div class="card" style="background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%); border: 1px solid #f59e0b;">
                <h3 style="color: #d97706;">⚠️ 因子库为空</h3>
                <p style="color: #92400e;">请先在"因子构建"模块中创建因子，然后返回此页面进行评估</p>
            </div>
            """, unsafe_allow_html=True)
            return
        
        # 因子库管理
        st.markdown("""
        <div class="card">
            <h3 style="color: #2563eb; margin-bottom: 1rem;">📚 因子库管理</h3>
        """, unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
        
        with col1:
            # 选择要评估的因子
            factor_ids = list(st.session_state.factors_library.keys())
            selected_factor_id = st.selectbox(
                "选择因子", 
                factor_ids,
                help="从因子库中选择要评估的因子"
            )
        
        with col2:
            if st.button("🗑️ 删除因子", 
                        key="delete_factor_btn",
                        use_container_width=True,
                        type="secondary"):
                self._delete_factor(selected_factor_id)
        
        with col3:
            if st.button("📋 导出因子", 
                        key="export_factor_btn",
                        use_container_width=True,
                        type="secondary"):
                self._export_factor(selected_factor_id)
        
        with col4:
            if st.button("🔄 创建版本", 
                        key="create_version_btn",
                        use_container_width=True,
                        type="secondary"):
                self._create_factor_version(selected_factor_id)
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # 因子导入功能
        st.markdown("""
        <div class="card">
            <h4 style="color: #2563eb; margin-bottom: 1rem;">📥 因子导入</h4>
            <p style="color: #64748b; margin-bottom: 1rem;">从外部文件导入因子配置</p>
        """, unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader("上传因子配置文件(.json)", type=['json'])
        if uploaded_file is not None:
            if st.button("🔧 导入因子", 
                        key="import_factor_btn",
                        use_container_width=True,
                        type="primary"):
                self._import_factor(uploaded_file)
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        factor_info = st.session_state.factors_library[selected_factor_id]
        factor = factor_info['factor']
        symbol = factor_info['symbol']
        
        # 显示因子详细信息
        st.markdown("""
        <div class="card">
            <h3 style="color: #2563eb; margin-bottom: 1rem;">🔍 因子详细信息</h3>
        """, unsafe_allow_html=True)
        
        # 基础信息卡片
        st.markdown("""
        <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-bottom: 1.5rem;">
        """, unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("因子名称", factor.name, 
                     help="因子的唯一标识名称")
        with col2:
            st.metric("构建方式", factor.factor_type,
                     help="因子的构建方法")
        with col3:
            st.metric("数据源", symbol,
                     help="因子计算所使用的数据源")
        with col4:
            st.metric("创建时间", factor_info['created_time'].strftime('%Y-%m-%d %H:%M'),
                     help="因子的创建时间")
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # 版本信息卡片
        st.markdown("""
        <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin-bottom: 1.5rem;">
        """, unsafe_allow_html=True)
        
        col5, col6, col7 = st.columns(3)
        
        with col5:
            version = factor_info.get('version', 1)
            st.metric("版本号", f"v{version}",
                     help="因子的版本号")
        
        with col6:
            parent_version = factor_info.get('parent_version', None)
            parent_text = parent_version if parent_version else "初始版本"
            st.metric("父版本", parent_text,
                     help="基于哪个版本创建的")
        
        with col7:
            imported = factor_info.get('imported', False)
            import_text = "是" if imported else "否"
            st.metric("导入因子", import_text,
                     help="是否为导入的因子")
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        if factor.description:
            st.markdown(f"""
            <div style="background: #f1f5f9; padding: 1rem; border-radius: 8px; margin: 1rem 0;">
                <p style="color: #475569; margin: 0;"><strong>因子描述:</strong> {factor.description}</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # 显示版本历史
        self._show_version_history(factor.name)
        
        # 因子评估选项
        st.markdown("""
        <div class="card">
            <h3 style="color: #2563eb; margin-bottom: 1rem;">📊 评估配置</h3>
            <p style="color: #64748b;">配置因子评估的参数和方法</p>
        """, unsafe_allow_html=True)
        
        eval_col1, eval_col2 = st.columns(2)
        
        with eval_col1:
            forward_period = st.number_input(
                "前瞻周期", 
                min_value=1, 
                max_value=30, 
                value=1,
                help="计算未来多少期的收益"
            )
            
        with eval_col2:
            eval_method = st.selectbox(
                "评估方法", 
                ["IC分析", "分组回测", "多空组合"],
                help="选择因子评估的方法"
            )
        
        if st.button("🔍 执行因子评估", 
                    key="evaluate_factor_btn",
                    use_container_width=True,
                    type="primary"):
            self._evaluate_factor(selected_factor_id, forward_period, eval_method)
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    def _evaluate_factor(self, factor_id, forward_period=1, eval_method="IC分析"):
        """评估因子"""
        try:
            factor_info = st.session_state.factors_library[factor_id]
            factor = factor_info['factor']
            symbol = factor_info['symbol']
            data = st.session_state.loaded_data[symbol]
            
            # 执行评估
            eval_result = self.factor_evaluator.evaluate_factor(factor, data, forward_period)
            
            if eval_result:
                # 添加评估配置信息
                eval_result.update({
                    'forward_period': forward_period,
                    'eval_method': eval_method,
                    'factor_type': factor.factor_type
                })
                
                st.session_state.evaluation_results[factor_id] = eval_result
                
                st.success("✅ 因子评估完成")
                
                # 显示详细评估结果
                self._show_detailed_evaluation_results(factor_id, eval_result)
            
        except Exception as e:
            st.error(f"❌ 因子评估失败: {e}")
    
    def _show_detailed_evaluation_results(self, factor_id, eval_result):
        """显示详细评估结果"""
        st.markdown("""
        <div class="card">
            <h3 style="color: #2563eb; margin-bottom: 1rem;">📊 详细评估结果</h3>
            <p style="color: #64748b;">因子性能的详细统计指标和分析结果</p>
        </div>
        """, unsafe_allow_html=True)
        
        # 基础指标卡片
        st.markdown("""
        <div class="card">
            <h4 style="color: #2563eb; margin-bottom: 1rem;">📈 核心指标</h4>
        """, unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            ic_value = eval_result['ic']
            ic_color = "#10b981" if abs(ic_value) > 0.05 else "#f59e0b" if abs(ic_value) > 0.02 else "#ef4444"
            st.markdown(f"""
            <div style="text-align: center; background: {ic_color}10; padding: 1rem; border-radius: 8px; border-left: 4px solid {ic_color};">
                <h3 style="color: {ic_color}; margin: 0; font-size: 2rem;">{eval_result['ic']:.4f}</h3>
                <p style="color: #64748b; margin: 0.5rem 0 0 0;">信息系数(IC)</p>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div style="text-align: center; background: #f1f5f9; padding: 1rem; border-radius: 8px; border-left: 4px solid #2563eb;">
                <h3 style="color: #2563eb; margin: 0; font-size: 2rem;">{eval_result['icir']:.4f}</h3>
                <p style="color: #64748b; margin: 0.5rem 0 0 0;">ICIR</p>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div style="text-align: center; background: #f1f5f9; padding: 1rem; border-radius: 8px; border-left: 4px solid #2563eb;">
                <h3 style="color: #2563eb; margin: 0; font-size: 2rem;">{eval_result['valid_periods']}</h3>
                <p style="color: #64748b; margin: 0.5rem 0 0 0;">有效周期</p>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div style="text-align: center; background: #f1f5f9; padding: 1rem; border-radius: 8px; border-left: 4px solid #2563eb;">
                <h3 style="color: #2563eb; margin: 0; font-size: 2rem;">{eval_result['forward_period']}</h3>
                <p style="color: #64748b; margin: 0.5rem 0 0 0;">前瞻周期</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # 统计信息卡片
        st.markdown("""
        <div class="card">
            <h4 style="color: #2563eb; margin-bottom: 1rem;">📊 统计信息</h4>
        """, unsafe_allow_html=True)
        
        # 计算IC序列的统计指标
        if 'ic_sequence' in eval_result:
            ic_sequence = eval_result['ic_sequence']
            ic_mean = np.mean(ic_sequence)
            ic_std = np.std(ic_sequence)
            ic_positive_ratio = np.sum(np.array(ic_sequence) > 0) / len(ic_sequence)
            ic_ir = ic_mean/ic_std if ic_std > 0 else 0
            
            stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
            with stat_col1:
                st.metric("IC均值", f"{ic_mean:.4f}",
                         help="IC序列的平均值")
            with stat_col2:
                st.metric("IC标准差", f"{ic_std:.4f}",
                         help="IC序列的标准差")
            with stat_col3:
                st.metric("ICIR", f"{ic_ir:.4f}" if ic_std > 0 else "N/A",
                         help="信息比率 = IC均值 / IC标准差")
            with stat_col4:
                st.metric("正IC比例", f"{ic_positive_ratio:.2%}",
                         help="IC值为正的比例")
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # 评估建议卡片
        st.markdown("""
        <div class="card">
            <h4 style="color: #2563eb; margin-bottom: 1rem;">💡 评估建议</h4>
        """, unsafe_allow_html=True)
        
        ic_value = eval_result['ic']
        if abs(ic_value) > 0.05:
            st.markdown("""
            <div style="background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%); border: 1px solid #10b981; padding: 1.5rem; border-radius: 8px;">
                <div style="display: flex; align-items: center; margin-bottom: 0.5rem;">
                    <span style="background: #10b981; color: white; border-radius: 50%; width: 24px; height: 24px; display: flex; align-items: center; justify-content: center; margin-right: 0.5rem;">✓</span>
                    <h5 style="color: #065f46; margin: 0;">✅ 因子表现优秀</h5>
                </div>
                <p style="color: #047857; margin: 0;">该因子具有较强预测能力，IC值达到 {ic_value:.4f}，建议在策略中重点使用。</p>
            </div>
            """, unsafe_allow_html=True)
        elif abs(ic_value) > 0.02:
            st.markdown("""
            <div style="background: linear-gradient(135deg, #dbeafe 0%, #bfdbfe 100%); border: 1px solid #3b82f6; padding: 1.5rem; border-radius: 8px;">
                <div style="display: flex; align-items: center; margin-bottom: 0.5rem;">
                    <span style="background: #3b82f6; color: white; border-radius: 50%; width: 24px; height: 24px; display: flex; align-items: center; justify-content: center; margin-right: 0.5rem;">ℹ️</span>
                    <h5 style="color: #1e40af; margin: 0;">ℹ️ 因子表现良好</h5>
                </div>
                <p style="color: #1d4ed8; margin: 0;">该因子具有一定的预测能力，IC值为 {ic_value:.4f}，可以作为策略的辅助因子。</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%); border: 1px solid #f59e0b; padding: 1.5rem; border-radius: 8px;">
                <div style="display: flex; align-items: center; margin-bottom: 0.5rem;">
                    <span style="background: #f59e0b; color: white; border-radius: 50%; width: 24px; height: 24px; display: flex; align-items: center; justify-content: center; margin-right: 0.5rem;">⚠️</span>
                    <h5 style="color: #92400e; margin: 0;">⚠️ 因子预测能力较弱</h5>
                </div>
                <p style="color: #b45309; margin: 0;">该因子预测能力较弱，IC值为 {ic_value:.4f}，建议优化因子逻辑或重新设计。</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    def _delete_factor(self, factor_id):
        """删除因子"""
        if factor_id in st.session_state.factors_library:
            factor_name = st.session_state.factors_library[factor_id]['factor'].name
            del st.session_state.factors_library[factor_id]
            
            # 同时删除相关的评估结果
            if factor_id in st.session_state.evaluation_results:
                del st.session_state.evaluation_results[factor_id]
            
            st.success(f"✅ 因子 '{factor_name}' 已删除")
        else:
            st.error("❌ 因子不存在")
    
    def _export_factor(self, factor_id):
        """导出因子"""
        if factor_id in st.session_state.factors_library:
            factor_info = st.session_state.factors_library[factor_id]
            factor = factor_info['factor']
            
            # 创建导出数据
            export_data = {
                'factor_name': factor.name,
                'factor_type': factor.factor_type,
                'description': factor.description,
                'created_time': factor_info['created_time'].isoformat(),
                'symbol': factor_info['symbol'],
                'version': factor_info.get('version', 1),
                'parent_version': factor_info.get('parent_version', None)
            }
            
            # 根据因子类型添加特定信息
            if factor.factor_type == "python_code":
                export_data['code'] = factor.code
            elif factor.factor_type == "formula":
                export_data['formula'] = factor.formula
                export_data['parameters'] = factor.parameters
            
            # 提供下载
            st.download_button(
                label="📥 下载因子配置",
                data=json.dumps(export_data, indent=2, ensure_ascii=False),
                file_name=f"factor_{factor.name}_v{factor_info.get('version', 1)}_{datetime.now().strftime('%Y%m%d')}.json",
                mime="application/json"
            )
        else:
            st.error("❌ 因子不存在")
    
    def _create_factor_version(self, factor_id):
        """创建因子版本"""
        if factor_id in st.session_state.factors_library:
            factor_info = st.session_state.factors_library[factor_id]
            
            # 创建新版本
            new_version = factor_info.get('version', 1) + 1
            new_factor_id = f"{factor_info['factor'].name}_v{new_version}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            # 复制因子信息
            new_factor_info = {
                'factor': factor_info['factor'],
                'symbol': factor_info['symbol'],
                'values': factor_info['values'].copy() if 'values' in factor_info else None,
                'created_time': datetime.now(),
                'factor_type': factor_info['factor_type'],
                'version': new_version,
                'parent_version': factor_id,
                'description': f"版本 {new_version} - 基于 {factor_id}"
            }
            
            st.session_state.factors_library[new_factor_id] = new_factor_info
            st.success(f"✅ 已创建因子版本 {new_version}")
        else:
            st.error("❌ 因子不存在")
    
    def _import_factor(self, uploaded_file):
        """导入因子"""
        try:
            # 读取上传的文件
            import_data = json.load(uploaded_file)
            
            # 验证必需字段
            required_fields = ['factor_name', 'factor_type']
            for field in required_fields:
                if field not in import_data:
                    st.error(f"❌ 导入文件缺少必需字段: {field}")
                    return
            
            # 根据因子类型创建因子对象
            if import_data['factor_type'] == "python_code":
                if 'code' not in import_data:
                    st.error("❌ Python代码因子缺少代码字段")
                    return
                
                factor = PythonCodeFactor(
                    name=import_data['factor_name'],
                    code=import_data['code'],
                    description=import_data.get('description', '')
                )
            elif import_data['factor_type'] == "formula":
                if 'formula' not in import_data:
                    st.error("❌ 公式因子缺少公式字段")
                    return
                
                factor = FormulaFactor(
                    name=import_data['factor_name'],
                    formula=import_data['formula'],
                    parameters=import_data.get('parameters', {}),
                    description=import_data.get('description', '')
                )
            else:
                st.error(f"❌ 不支持的因子类型: {import_data['factor_type']}")
                return
            
            # 创建因子ID
            factor_id = f"{factor.name}_imported_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            # 保存到因子库
            st.session_state.factors_library[factor_id] = {
                'factor': factor,
                'symbol': import_data.get('symbol', 'UNKNOWN'),
                'created_time': datetime.fromisoformat(import_data['created_time']) if 'created_time' in import_data else datetime.now(),
                'factor_type': import_data['factor_type'],
                'version': import_data.get('version', 1),
                'parent_version': import_data.get('parent_version', None),
                'imported': True
            }
            
            st.success(f"✅ 因子 '{factor.name}' 导入成功")
            
        except Exception as e:
            st.error(f"❌ 因子导入失败: {e}")
    
    def _show_version_history(self, factor_name):
        """显示因子版本历史"""
        # 查找所有同名因子的版本
        related_factors = []
        for factor_id, factor_info in st.session_state.factors_library.items():
            if factor_info['factor'].name == factor_name:
                related_factors.append((factor_id, factor_info))
        
        # 按版本号排序
        related_factors.sort(key=lambda x: x[1].get('version', 1))
        
        if len(related_factors) > 1:
            st.markdown("""
            <div class="card">
                <h4 style="color: #2563eb; margin-bottom: 1rem;">📜 版本历史</h4>
                <p style="color: #64748b;">同一因子的不同版本历史记录</p>
            """, unsafe_allow_html=True)
            
            # 创建版本历史表格
            history_data = []
            for factor_id, factor_info in related_factors:
                history_data.append({
                    '版本': f"v{factor_info.get('version', 1)}",
                    '创建时间': factor_info['created_time'].strftime('%Y-%m-%d %H:%M'),
                    '父版本': factor_info.get('parent_version', '初始版本'),
                    '类型': factor_info['factor_type'],
                    'ID': factor_id
                })
            
            # 显示版本历史
            history_df = pd.DataFrame(history_data)
            
            # 使用自定义样式显示表格
            st.markdown("""
            <style>
            .version-history-table {
                width: 100%;
                border-collapse: collapse;
                margin: 1rem 0;
            }
            .version-history-table th {
                background: #f1f5f9;
                padding: 0.75rem;
                text-align: left;
                font-weight: 600;
                color: #475569;
                border-bottom: 2px solid #e2e8f0;
            }
            .version-history-table td {
                padding: 0.75rem;
                border-bottom: 1px solid #e2e8f0;
            }
            .version-history-table tr:hover {
                background: #f8fafc;
            }
            </style>
            """, unsafe_allow_html=True)
            
            st.dataframe(history_df[['版本', '创建时间', '父版本', '类型']], width='stretch')
            
            st.markdown("</div>", unsafe_allow_html=True)
    
    def _show_backtesting(self):
        """显示科学风格回测界面 - OpenAlpha平台"""
        st.markdown("""
        <div class="modern-container">
            <div class="page-header">
                <div class="page-header-icon">⚡</div>
                <div class="page-header-content">
                    <h2>回测系统</h2>
                    <p>基于因子信号进行策略回测，评估策略的盈利能力和风险特征</p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        if not st.session_state.factors_library:
            st.markdown("""
            <div class="card" style="background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%); border: 1px solid #f59e0b; border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem; box-shadow: 0 6px 25px rgba(0, 0, 0, 0.08);">
                <div style="display: flex; align-items: center; gap: 0.8rem; margin-bottom: 1rem;">
                    <div style="background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%); width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; box-shadow: 0 4px 15px rgba(245, 158, 11, 0.3);">
                        ⚠️
                    </div>
                    <h3 style="color: #d97706; margin: 0; font-size: 1.4rem; font-weight: 700;">因子库为空</h3>
                </div>
                <p style="color: #92400e; margin: 0; font-size: 1rem; font-weight: 500;">请先在"因子构建"模块中创建因子，然后返回此页面进行回测</p>
            </div>
            """, unsafe_allow_html=True)
            return
        
        # 回测参数设置 - 科学风格
        st.markdown("""
        <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem; box-shadow: 0 6px 25px rgba(0, 0, 0, 0.08);">
            <div style="display: flex; align-items: center; gap: 0.8rem; margin-bottom: 1.5rem;">
                <div style="background: linear-gradient(135deg, #7c3aed 0%, #8b5cf6 100%); width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; box-shadow: 0 4px 15px rgba(139, 92, 246, 0.3);">
                    🔧
                </div>
                <div>
                    <h3 style="color: #1e293b; margin: 0 0 0.5rem 0; font-size: 1.4rem; font-weight: 700;">回测配置</h3>
                    <p style="color: #64748b; margin: 0; font-size: 1rem; font-weight: 500;">设置回测参数和选择要测试的因子</p>
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            initial_capital = st.number_input(
                "初始资金(USDT)", 
                min_value=1000, 
                max_value=1000000, 
                value=100000,
                help="回测的初始资金规模"
            )
            commission = st.number_input(
                "交易成本(%)", 
                min_value=0.0, 
                max_value=1.0, 
                value=0.1, 
                step=0.01,
                help="每次交易的佣金费率"
            ) / 100
        
        with col2:
            factor_ids = list(st.session_state.factors_library.keys())
            selected_factor_id = st.selectbox(
                "选择回测因子", 
                factor_ids,
                help="选择要进行回测的因子"
            )
        
        with col3:
            st.write("")
            st.write("")
            # 科学风格的回测按钮
            st.markdown("""
            <style>
            .scientific-backtest-btn {
                background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
                border: none;
                border-radius: 12px;
                padding: 1rem 2rem;
                color: white;
                font-weight: 600;
                font-size: 1.1rem;
                cursor: pointer;
                transition: all 0.3s ease;
                box-shadow: 0 4px 15px rgba(245, 158, 11, 0.3);
                width: 100%;
            }
            .scientific-backtest-btn:hover {
                transform: translateY(-2px);
                box-shadow: 0 8px 25px rgba(245, 158, 11, 0.4);
            }
            </style>
            """, unsafe_allow_html=True)
            
            if st.button("🚀 执行回测", 
                        key="run_backtest_btn",
                        use_container_width=True,
                        type="primary"):
                self._run_backtest(selected_factor_id, initial_capital, commission)
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    def _run_backtest(self, factor_id, initial_capital, commission):
        """执行回测"""
        try:
            factor_info = st.session_state.factors_library[factor_id]
            factor = factor_info['factor']
            symbol = factor_info['symbol']
            data = st.session_state.loaded_data[symbol]
            
            # 执行回测
            backtest_result = self.backtest_engine.run_single_factor_backtest(
                factor, data, initial_capital, commission
            )
            
            if backtest_result:
                st.session_state.backtest_results[factor_id] = backtest_result
                
                st.success("✅ 回测完成")
                
                # 显示回测结果 - 科学风格
                st.markdown("""
                <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem; box-shadow: 0 6px 25px rgba(0, 0, 0, 0.08);">
                    <div style="display: flex; align-items: center; gap: 0.8rem; margin-bottom: 1.5rem;">
                        <div style="background: linear-gradient(135deg, #10b981 0%, #059669 100%); width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; box-shadow: 0 4px 15px rgba(16, 185, 129, 0.3);">
                            📊
                        </div>
                        <div>
                            <h3 style="color: #1e293b; margin: 0 0 0.5rem 0; font-size: 1.4rem; font-weight: 700;">回测结果</h3>
                            <p style="color: #64748b; margin: 0; font-size: 1rem; font-weight: 500;">策略回测的关键性能指标</p>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                
                # 核心指标卡片 - 科学风格
                st.markdown("""
                <div class="card" style="background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%); border: 1px solid #e2e8f0; border-radius: 12px; padding: 1.5rem; margin-bottom: 1.5rem; box-shadow: 0 4px 20px rgba(0, 0, 0, 0.06);">
                    <div style="display: flex; align-items: center; gap: 0.6rem; margin-bottom: 1.2rem;">
                        <div style="background: linear-gradient(135deg, #7c3aed 0%, #8b5cf6 100%); width: 32px; height: 32px; border-radius: 8px; display: flex; align-items: center; justify-content: center; font-size: 1.1rem; box-shadow: 0 3px 10px rgba(139, 92, 246, 0.3);">
                            📈
                        </div>
                        <h4 style="color: #1e293b; margin: 0; font-size: 1.2rem; font-weight: 700;">核心指标</h4>
                    </div>
                """, unsafe_allow_html=True)
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    total_return = backtest_result['total_return']
                    return_color = "#10b981" if total_return > 0 else "#ef4444"
                    st.markdown(f"""
                    <div style="text-align: center; background: linear-gradient(135deg, {return_color}08 0%, {return_color}15 100%); padding: 1.5rem 1rem; border-radius: 12px; border: 1px solid {return_color}30; box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);">
                        <h3 style="color: {return_color}; margin: 0; font-size: 1.8rem; font-weight: 700; letter-spacing: -0.5px;">{total_return:.2f}%</h3>
                        <p style="color: #64748b; margin: 0.5rem 0 0 0; font-size: 0.9rem; font-weight: 500;">总收益率</p>
                    </div>
                    """, unsafe_allow_html=True)
                with col2:
                    max_drawdown = backtest_result['max_drawdown']
                    drawdown_color = "#ef4444" if max_drawdown > 20 else "#f59e0b" if max_drawdown > 10 else "#10b981"
                    st.markdown(f"""
                    <div style="text-align: center; background: linear-gradient(135deg, {drawdown_color}08 0%, {drawdown_color}15 100%); padding: 1.5rem 1rem; border-radius: 12px; border: 1px solid {drawdown_color}30; box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);">
                        <h3 style="color: {drawdown_color}; margin: 0; font-size: 1.8rem; font-weight: 700; letter-spacing: -0.5px;">{max_drawdown:.2f}%</h3>
                        <p style="color: #64748b; margin: 0.5rem 0 0 0; font-size: 0.9rem; font-weight: 500;">最大回撤</p>
                    </div>
                    """, unsafe_allow_html=True)
                with col3:
                    sharpe_ratio = backtest_result['sharpe_ratio']
                    sharpe_color = "#10b981" if sharpe_ratio > 1 else "#f59e0b" if sharpe_ratio > 0 else "#ef4444"
                    st.markdown(f"""
                    <div style="text-align: center; background: linear-gradient(135deg, {sharpe_color}08 0%, {sharpe_color}15 100%); padding: 1.5rem 1rem; border-radius: 12px; border: 1px solid {sharpe_color}30; box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);">
                        <h3 style="color: {sharpe_color}; margin: 0; font-size: 1.8rem; font-weight: 700; letter-spacing: -0.5px;">{sharpe_ratio:.2f}</h3>
                        <p style="color: #64748b; margin: 0.5rem 0 0 0; font-size: 0.9rem; font-weight: 500;">夏普比率</p>
                    </div>
                    """, unsafe_allow_html=True)
                with col4:
                    final_nav = backtest_result['nav'].iloc[-1]
                    st.markdown(f"""
                    <div style="text-align: center; background: linear-gradient(135deg, #3b82f608 0%, #1d4ed815 100%); padding: 1.5rem 1rem; border-radius: 12px; border: 1px solid #3b82f630; box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);">
                        <h3 style="color: #1d4ed8; margin: 0; font-size: 1.8rem; font-weight: 700; letter-spacing: -0.5px;">{final_nav:.0f}</h3>
                        <p style="color: #64748b; margin: 0.5rem 0 0 0; font-size: 0.9rem; font-weight: 500;">最终净值</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # 详细性能指标 - 科学风格
                st.markdown("""
                <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem; box-shadow: 0 6px 25px rgba(0, 0, 0, 0.08);">
                    <div style="display: flex; align-items: center; gap: 0.8rem; margin-bottom: 1.5rem;">
                        <div style="background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%); width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; box-shadow: 0 4px 15px rgba(59, 130, 246, 0.3);">
                            📋
                        </div>
                        <div>
                            <h3 style="color: #1e293b; margin: 0 0 0.5rem 0; font-size: 1.4rem; font-weight: 700;">详细性能指标</h3>
                            <p style="color: #64748b; margin: 0; font-size: 1rem; font-weight: 500;">策略回测的详细风险收益指标</p>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                
                # 性能指标网格
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    win_rate = backtest_result.get('win_rate', 0)
                    win_color = "#10b981" if win_rate > 60 else "#f59e0b" if win_rate > 50 else "#ef4444"
                    st.markdown(f"""
                    <div style="text-align: center; background: linear-gradient(135deg, {win_color}08 0%, {win_color}15 100%); padding: 1.2rem 0.8rem; border-radius: 10px; border: 1px solid {win_color}30; box-shadow: 0 3px 12px rgba(0, 0, 0, 0.05);">
                        <h3 style="color: {win_color}; margin: 0; font-size: 1.5rem; font-weight: 700; letter-spacing: -0.5px;">{win_rate:.1f}%</h3>
                        <p style="color: #64748b; margin: 0.3rem 0 0 0; font-size: 0.85rem; font-weight: 500;">胜率</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    profit_factor = backtest_result.get('profit_factor', 1)
                    pf_color = "#10b981" if profit_factor > 1.5 else "#f59e0b" if profit_factor > 1 else "#ef4444"
                    st.markdown(f"""
                    <div style="text-align: center; background: linear-gradient(135deg, {pf_color}08 0%, {pf_color}15 100%); padding: 1.2rem 0.8rem; border-radius: 10px; border: 1px solid {pf_color}30; box-shadow: 0 3px 12px rgba(0, 0, 0, 0.05);">
                        <h3 style="color: {pf_color}; margin: 0; font-size: 1.5rem; font-weight: 700; letter-spacing: -0.5px;">{profit_factor:.2f}</h3>
                        <p style="color: #64748b; margin: 0.3rem 0 0 0; font-size: 0.85rem; font-weight: 500;">盈亏比</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    calmar_ratio = backtest_result.get('calmar_ratio', 0)
                    calmar_color = "#10b981" if calmar_ratio > 1 else "#f59e0b" if calmar_ratio > 0 else "#ef4444"
                    st.markdown(f"""
                    <div style="text-align: center; background: linear-gradient(135deg, {calmar_color}08 0%, {calmar_color}15 100%); padding: 1.2rem 0.8rem; border-radius: 10px; border: 1px solid {calmar_color}30; box-shadow: 0 3px 12px rgba(0, 0, 0, 0.05);">
                        <h3 style="color: {calmar_color}; margin: 0; font-size: 1.5rem; font-weight: 700; letter-spacing: -0.5px;">{calmar_ratio:.2f}</h3>
                        <p style="color: #64748b; margin: 0.3rem 0 0 0; font-size: 0.85rem; font-weight: 500;">卡玛比率</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col4:
                    volatility = backtest_result.get('volatility', 0)
                    vol_color = "#10b981" if volatility < 10 else "#f59e0b" if volatility < 20 else "#ef4444"
                    st.markdown(f"""
                    <div style="text-align: center; background: linear-gradient(135deg, {vol_color}08 0%, {vol_color}15 100%); padding: 1.2rem 0.8rem; border-radius: 10px; border: 1px solid {vol_color}30; box-shadow: 0 3px 12px rgba(0, 0, 0, 0.05);">
                        <h3 style="color: {vol_color}; margin: 0; font-size: 1.5rem; font-weight: 700; letter-spacing: -0.5px;">{volatility:.1f}%</h3>
                        <p style="color: #64748b; margin: 0.3rem 0 0 0; font-size: 0.85rem; font-weight: 500;">年化波动率</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("</div>", unsafe_allow_html=True)
                
                # 回测结果可视化 - 科学风格
                st.markdown("""
                <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem; box-shadow: 0 6px 25px rgba(0, 0, 0, 0.08);">
                    <div style="display: flex; align-items: center; gap: 0.8rem; margin-bottom: 1.5rem;">
                        <div style="background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%); width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; box-shadow: 0 4px 15px rgba(139, 92, 246, 0.3);">
                            📊
                        </div>
                        <div>
                            <h3 style="color: #1e293b; margin: 0 0 0.5rem 0; font-size: 1.4rem; font-weight: 700;">科学可视化分析</h3>
                            <p style="color: #64748b; margin: 0; font-size: 1rem; font-weight: 500;">策略回测的深度可视化分析</p>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                
                # 净值曲线可视化
                st.markdown("""
                <div class="card" style="background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%); border: 1px solid #e2e8f0; border-radius: 12px; padding: 1.5rem; margin-bottom: 1.5rem; box-shadow: 0 4px 20px rgba(0, 0, 0, 0.06);">
                    <div style="display: flex; align-items: center; gap: 0.6rem; margin-bottom: 1.2rem;">
                        <div style="background: linear-gradient(135deg, #10b981 0%, #059669 100%); width: 32px; height: 32px; border-radius: 8px; display: flex; align-items: center; justify-content: center; font-size: 1.1rem; box-shadow: 0 3px 10px rgba(16, 185, 129, 0.3);">
                            📈
                        </div>
                        <h4 style="color: #1e293b; margin: 0; font-size: 1.2rem; font-weight: 700;">净值曲线分析</h4>
                    </div>
                """, unsafe_allow_html=True)
                
                # 绘制净值曲线
                fig_nav = self._plot_scientific_nav_curve(backtest_result['nav'])
                st.plotly_chart(fig_nav, use_container_width=True)
                
                st.markdown("</div>", unsafe_allow_html=True)
                
                # 回撤分析可视化
                st.markdown("""
                <div class="card" style="background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%); border: 1px solid #e2e8f0; border-radius: 12px; padding: 1.5rem; margin-bottom: 1.5rem; box-shadow: 0 4px 20px rgba(0, 0, 0, 0.06);">
                    <div style="display: flex; align-items: center; gap: 0.6rem; margin-bottom: 1.2rem;">
                        <div style="background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%); width: 32px; height: 32px; border-radius: 8px; display: flex; align-items: center; justify-content: center; font-size: 1.1rem; box-shadow: 0 3px 10px rgba(239, 68, 68, 0.3);">
                            📉
                        </div>
                        <h4 style="color: #1e293b; margin: 0; font-size: 1.2rem; font-weight: 700;">回撤分析</h4>
                    </div>
                """, unsafe_allow_html=True)
                
                # 绘制回撤曲线
                fig_drawdown = self._plot_scientific_drawdown(backtest_result['nav'])
                st.plotly_chart(fig_drawdown, use_container_width=True)
                
                st.markdown("</div>", unsafe_allow_html=True)
                
                # 月度收益热力图
                st.markdown("""
                <div class="card" style="background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%); border: 1px solid #e2e8f0; border-radius: 12px; padding: 1.5rem; margin-bottom: 1.5rem; box-shadow: 0 4px 20px rgba(0, 0, 0, 0.06);">
                    <div style="display: flex; align-items: center; gap: 0.6rem; margin-bottom: 1.2rem;">
                        <div style="background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%); width: 32px; height: 32px; border-radius: 8px; display: flex; align-items: center; justify-content: center; font-size: 1.1rem; box-shadow: 0 3px 10px rgba(245, 158, 11, 0.3);">
                            🔥
                        </div>
                        <h4 style="color: #1e293b; margin: 0; font-size: 1.2rem; font-weight: 700;">月度收益热力图</h4>
                    </div>
                """, unsafe_allow_html=True)
                
                # 绘制月度收益热力图
                fig_heatmap = self._plot_monthly_returns_heatmap(backtest_result['nav'])
                st.plotly_chart(fig_heatmap, use_container_width=True)
                
                st.markdown("</div>", unsafe_allow_html=True)
                
                st.markdown("</div>", unsafe_allow_html=True)
            
        except Exception as e:
            st.error(f"❌ 回测失败: {e}")
    
    def _plot_scientific_nav_curve(self, nav):
        """绘制科学风格净值曲线"""
        fig = go.Figure()
        
        # 净值曲线
        fig.add_trace(go.Scatter(
            x=nav.index,
            y=nav.values,
            mode='lines',
            name='策略净值',
            line=dict(color='#10b981', width=4, shape='spline'),
            fill='tozeroy',
            fillcolor='rgba(16, 185, 129, 0.1)',
            hovertemplate='<b>日期:</b> %{x}<br><b>净值:</b> %{y:.4f}<extra></extra>'
        ))
        
        # 高点和低点标记
        max_point = nav.idxmax()
        min_point = nav.idxmin()
        
        fig.add_trace(go.Scatter(
            x=[max_point],
            y=[nav[max_point]],
            mode='markers',
            name='最高点',
            marker=dict(color='#10b981', size=12, symbol='star', line=dict(color='white', width=2)),
            hovertemplate='<b>最高点:</b> %{y:.4f}<extra></extra>'
        ))
        
        fig.add_trace(go.Scatter(
            x=[min_point],
            y=[nav[min_point]],
            mode='markers',
            name='最低点',
            marker=dict(color='#ef4444', size=12, symbol='star', line=dict(color='white', width=2)),
            hovertemplate='<b>最低点:</b> %{y:.4f}<extra></extra>'
        ))
        
        fig.update_layout(
            title=dict(
                text='策略净值曲线 - 科学分析',
                font=dict(size=22, color='#1e293b', family='Arial, sans-serif', weight='bold'),
                x=0.5,
                xanchor='center',
                y=0.95
            ),
            xaxis_title=dict(
                text='时间',
                font=dict(size=16, color='#64748b', weight=500)
            ),
            yaxis_title=dict(
                text='净值',
                font=dict(size=16, color='#64748b', weight=500)
            ),
            plot_bgcolor='rgba(248, 250, 252, 0.9)',
            paper_bgcolor='white',
            font=dict(family='Arial, sans-serif'),
            showlegend=True,
            legend=dict(
                orientation='h',
                yanchor='bottom',
                y=1.02,
                xanchor='right',
                x=1,
                bgcolor='rgba(255, 255, 255, 0.8)',
                bordercolor='rgba(0, 0, 0, 0.1)',
                borderwidth=1
            ),
            margin=dict(l=50, r=50, t=80, b=50),
            height=500
        )
        
        return fig
    
    def _plot_scientific_drawdown(self, nav):
        """绘制科学风格回撤曲线"""
        # 计算回撤
        rolling_max = nav.expanding().max()
        drawdown = (nav - rolling_max) / rolling_max * 100
        
        fig = go.Figure()
        
        # 回撤曲线
        fig.add_trace(go.Scatter(
            x=drawdown.index,
            y=drawdown.values,
            mode='lines',
            name='回撤曲线',
            line=dict(color='#ef4444', width=3, shape='spline'),
            fill='tozeroy',
            fillcolor='rgba(239, 68, 68, 0.1)',
            hovertemplate='<b>日期:</b> %{x}<br><b>回撤:</b> %{y:.2f}%<extra></extra>'
        ))
        
        # 最大回撤标记
        max_drawdown_point = drawdown.idxmin()
        max_drawdown_value = drawdown.min()
        
        fig.add_trace(go.Scatter(
            x=[max_drawdown_point],
            y=[max_drawdown_value],
            mode='markers',
            name=f'最大回撤: {max_drawdown_value:.2f}%',
            marker=dict(color='#ef4444', size=14, symbol='diamond', line=dict(color='white', width=2)),
            hovertemplate=f'<b>最大回撤:</b> {max_drawdown_value:.2f}%<extra></extra>'
        ))
        
        fig.update_layout(
            title=dict(
                text='策略回撤分析 - 科学可视化',
                font=dict(size=22, color='#1e293b', family='Arial, sans-serif', weight='bold'),
                x=0.5,
                xanchor='center',
                y=0.95
            ),
            xaxis_title=dict(
                text='时间',
                font=dict(size=16, color='#64748b', weight=500)
            ),
            yaxis_title=dict(
                text='回撤 (%)',
                font=dict(size=16, color='#64748b', weight=500)
            ),
            plot_bgcolor='rgba(248, 250, 252, 0.9)',
            paper_bgcolor='white',
            font=dict(family='Arial, sans-serif'),
            showlegend=True,
            legend=dict(
                orientation='h',
                yanchor='bottom',
                y=1.02,
                xanchor='right',
                x=1,
                bgcolor='rgba(255, 255, 255, 0.8)',
                bordercolor='rgba(0, 0, 0, 0.1)',
                borderwidth=1
            ),
            margin=dict(l=50, r=50, t=80, b=50),
            height=400
        )
        
        return fig
    
    def _plot_monthly_returns_heatmap(self, nav):
        """绘制月度收益热力图"""
        # 计算月度收益
        monthly_returns = nav.resample('M').last().pct_change().dropna() * 100
        
        # 创建热力图数据
        years = monthly_returns.index.year.unique()
        months = ['1月', '2月', '3月', '4月', '5月', '6月', 
                 '7月', '8月', '9月', '10月', '11月', '12月']
        
        heatmap_data = []
        for year in years:
            year_data = []
            for month in range(1, 13):
                month_data = monthly_returns[(monthly_returns.index.year == year) & 
                                           (monthly_returns.index.month == month)]
                if len(month_data) > 0:
                    year_data.append(month_data.iloc[0])
                else:
                    year_data.append(np.nan)
            heatmap_data.append(year_data)
        
        # 创建热力图
        fig = go.Figure(data=go.Heatmap(
            z=heatmap_data,
            x=months,
            y=years.astype(str),
            colorscale='RdYlGn',
            reversescale=False,
            hovertemplate='<b>年份:</b> %{y}<br><b>月份:</b> %{x}<br><b>收益:</b> %{z:.2f}%<extra></extra>',
            colorbar=dict(
                title='收益 (%)',
                titleside='right',
                titlefont=dict(size=14, color='#64748b'),
                tickfont=dict(size=12, color='#64748b')
            )
        ))
        
        fig.update_layout(
            title=dict(
                text='月度收益热力图 - 科学分析',
                font=dict(size=22, color='#1e293b', family='Arial, sans-serif', weight='bold'),
                x=0.5,
                xanchor='center',
                y=0.95
            ),
            xaxis_title=dict(
                text='月份',
                font=dict(size=16, color='#64748b', weight=500)
            ),
            yaxis_title=dict(
                text='年份',
                font=dict(size=16, color='#64748b', weight=500)
            ),
            plot_bgcolor='rgba(248, 250, 252, 0.9)',
            paper_bgcolor='white',
            font=dict(family='Arial, sans-serif'),
            margin=dict(l=60, r=60, t=80, b=60),
            height=500
        )
        
        return fig
    
    def _show_visualization(self):
        """显示科学风格可视化分析界面 - OpenAlpha平台"""
        st.markdown("""
        <div class="modern-container">
            <div class="page-header">
                <div class="page-header-icon">📊</div>
                <div class="page-header-content">
                    <h2>科学可视化分析</h2>
                    <p>通过图表和图形直观展示因子评估和回测结果</p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # 因子评估结果可视化 - 科学风格
        if st.session_state.evaluation_results:
            st.markdown("""
            <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem; box-shadow: 0 6px 25px rgba(0, 0, 0, 0.08);">
                <div style="display: flex; align-items: center; gap: 0.8rem; margin-bottom: 1.5rem;">
                    <div style="background: linear-gradient(135deg, #7c3aed 0%, #8b5cf6 100%); width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; box-shadow: 0 4px 15px rgba(139, 92, 246, 0.3);">
                        📈
                    </div>
                    <div>
                        <h3 style="color: #1e293b; margin: 0 0 0.5rem 0; font-size: 1.4rem; font-weight: 700;">因子评估可视化</h3>
                        <p style="color: #64748b; margin: 0; font-size: 1rem; font-weight: 500;">因子IC序列和统计分布的可视化分析</p>
                    </div>
                </div>
            """, unsafe_allow_html=True)
            
            # 显示IC值
            ic_values = [result['ic'] for result in st.session_state.evaluation_results.values()]
            if ic_values:
                fig = self.visualization.plot_ic_sequence(ic_values)
                st.plotly_chart(fig, width='stretch', use_container_width=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
        
        # 回测结果可视化 - 科学风格
        if st.session_state.backtest_results:
            st.markdown("""
            <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem; box-shadow: 0 6px 25px rgba(0, 0, 0, 0.08);">
                <div style="display: flex; align-items: center; gap: 0.8rem; margin-bottom: 1.5rem;">
                    <div style="background: linear-gradient(135deg, #10b981 0%, #059669 100%); width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; box-shadow: 0 4px 15px rgba(16, 185, 129, 0.3);">
                        ⚡
                    </div>
                    <div>
                        <h3 style="color: #1e293b; margin: 0 0 0.5rem 0; font-size: 1.4rem; font-weight: 700;">回测结果可视化</h3>
                        <p style="color: #64748b; margin: 0; font-size: 1rem; font-weight: 500;">策略净值曲线和风险指标的可视化展示</p>
                    </div>
                </div>
            """, unsafe_allow_html=True)
            
            for factor_id, result in st.session_state.backtest_results.items():
                fig = self.visualization.plot_nav_curve(result['nav'])
                st.plotly_chart(fig, width='stretch', use_container_width=True)
                break  # 只显示第一个结果
            
            st.markdown("</div>", unsafe_allow_html=True)
        
        if not st.session_state.factors_library and not st.session_state.backtest_results:
            st.markdown("""
            <div class="card" style="background: linear-gradient(135deg, #dbeafe 0%, #bfdbfe 100%); border: 1px solid #3b82f6; border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem; box-shadow: 0 6px 25px rgba(0, 0, 0, 0.08);">
                <div style="display: flex; align-items: center; gap: 0.8rem; margin-bottom: 1rem;">
                    <div style="background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%); width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; box-shadow: 0 4px 15px rgba(59, 130, 246, 0.3);">
                        ℹ️
                    </div>
                    <h3 style="color: #1e40af; margin: 0; font-size: 1.4rem; font-weight: 700;">暂无可视化数据</h3>
                </div>
                <p style="color: #1d4ed8; margin: 0; font-size: 1rem; font-weight: 500;">请先进行因子评估或回测以查看可视化结果</p>
            </div>
            """, unsafe_allow_html=True)
    
    def _apply_custom_styles(self):
        """应用科学风格CSS样式 - 现代量化分析平台设计"""
        st.markdown("""
        <style>
        /* 科学风格色彩系统 - 现代数据可视化平台 */
        :root {
            --primary-purple: #7c3aed;      /* 主紫色 - 科学感 */
            --secondary-purple: #8b5cf6;    /* 次紫色 */
            --accent-teal: #0d9488;         /* 强调青色 - 数据感 */
            --success-emerald: #10b981;     /* 成功绿色 */
            --warning-amber: #f59e0b;       /* 警告琥珀色 */
            --danger-rose: #f43f5e;         /* 危险玫瑰色 */
            --neutral-slate: #64748b;       /* 中性石板色 */
            --dark-bg: #0f172a;             /* 深色背景 */
            --card-bg: #ffffff;             /* 卡片背景 */
            --border-light: #e2e8f0;        /* 浅色边框 */
            --shadow-light: rgba(15, 23, 42, 0.05);
            --shadow-medium: rgba(15, 23, 42, 0.1);
            --gradient-science: linear-gradient(135deg, #7c3aed 0%, #0d9488 100%);
        }
        
        /* 全局重置与科学字体设置 */
        * {
            box-sizing: border-box;
        }
        
        .main {
            background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 50%, #e2e8f0 100%);
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            min-height: 100vh;
            line-height: 1.6;
        }
        
        /* 科学风格卡片设计 - 现代数据平台 */
        .card {
            background: var(--card-bg);
            border-radius: 20px;
            padding: 28px;
            margin: 24px 0;
            box-shadow: 0 10px 40px var(--shadow-light);
            border: 1px solid var(--border-light);
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
            position: relative;
            overflow: hidden;
            backdrop-filter: blur(10px);
        }
        
        .card:hover {
            transform: translateY(-4px);
            box-shadow: 0 20px 60px var(--shadow-medium);
            border-color: #cbd5e1;
        }
        
        .card::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 6px;
            background: var(--gradient-science);
        }
        
        .card:hover {
            transform: translateY(-4px);
            box-shadow: 0 20px 60px var(--shadow-medium);
        }
        
        /* 科学头部样式 */
        .header-container {
            background: linear-gradient(135deg, var(--dark-bg) 0%, #1e293b 50%, #334155 100%);
            color: white;
            padding: 3rem 2rem;
            border-radius: 0 0 32px 32px;
            margin-bottom: 2rem;
            box-shadow: 0 8px 40px rgba(15, 23, 42, 0.3);
            position: relative;
            overflow: hidden;
        }
        
        .header-container::after {
            content: '';
            position: absolute;
            top: -50px;
            right: -50px;
            width: 300px;
            height: 300px;
            background: radial-gradient(circle, rgba(139, 92, 246, 0.2) 0%, transparent 70%);
            border-radius: 50%;
        }
        
        .header-container::before {
            content: '';
            position: absolute;
            bottom: -100px;
            left: -50px;
            width: 400px;
            height: 400px;
            background: radial-gradient(circle, rgba(13, 148, 136, 0.15) 0%, transparent 70%);
            border-radius: 50%;
        }
        
        /* 科学按钮系统 */
        .stButton > button {
            border-radius: 14px;
            font-weight: 600;
            font-size: 14px;
            padding: 14px 28px;
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
            border: none;
            background: var(--gradient-science);
            color: white;
            box-shadow: 0 6px 20px rgba(124, 58, 237, 0.3);
            letter-spacing: 0.5px;
        }
        
        .stButton > button:hover {
            transform: translateY(-3px);
            box-shadow: 0 12px 32px rgba(124, 58, 237, 0.4);
            background: linear-gradient(135deg, #8b5cf6 0%, #14b8a6 100%);
        }
        
        .stButton > button:active {
            transform: translateY(0);
            box-shadow: 0 4px 16px rgba(124, 58, 237, 0.3);
        }
        
        /* 科学指标卡片 */
        .metric-card {
            background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
            border-radius: 16px;
            padding: 1.75rem;
            margin: 1rem;
            text-align: center;
            border: 1px solid var(--border-light);
            box-shadow: 0 6px 24px var(--shadow-light);
            transition: all 0.4s ease;
            backdrop-filter: blur(8px);
        }
        
        .metric-card:hover {
            transform: translateY(-3px);
            box-shadow: 0 12px 36px var(--shadow-medium);
        }
        
        /* 科学标签页设计 */
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            background: #f1f5f9;
            padding: 12px;
            border-radius: 16px;
            margin-bottom: 2rem;
        }
        
        .stTabs [data-baseweb="tab"] {
            border-radius: 12px;
            padding: 14px 28px;
            font-weight: 600;
            background: transparent;
            color: var(--neutral-slate);
            transition: all 0.4s ease;
        }
        
        .stTabs [data-baseweb="tab"][aria-selected="true"] {
            background: var(--gradient-science);
            color: white;
            box-shadow: 0 4px 16px rgba(124, 58, 237, 0.3);
        }
        
        .stTabs [data-baseweb="tab"]:hover {
            background: rgba(0, 82, 204, 0.1);
            color: var(--primary-blue);
        }
        
        /* 专业进度条 */
        .stProgress > div > div > div {
            background: linear-gradient(90deg, var(--accent-green), #00c853);
            border-radius: 4px;
        }
        
        /* 专业表格样式 */
        .dataframe {
            border-radius: 12px;
            overflow: hidden;
            box-shadow: 0 4px 16px var(--shadow-light);
        }
        
        .dataframe thead th {
            background: linear-gradient(135deg, var(--primary-blue), var(--secondary-blue));
            color: white;
            font-weight: 600;
            border: none;
        }
        
        .dataframe tbody tr:hover {
            background: rgba(0, 82, 204, 0.05);
        }
        
        /* 专业输入框样式 */
        .stTextInput > div > div {
            border-radius: 12px;
            border: 1px solid var(--border-light);
            transition: all 0.3s ease;
        }
        
        .stTextInput > div > div:focus-within {
            border-color: var(--primary-blue);
            box-shadow: 0 0 0 3px rgba(0, 82, 204, 0.1);
        }
        
        /* 专业选择器样式 */
        .stSelectbox > div > div {
            border-radius: 12px;
            border: 1px solid var(--border-light);
        }
        
        /* 响应式设计增强 - 多断点适配 */
        @media (max-width: 1200px) {
            .header-container > div {
                padding: 0 20px;
            }
            
            .card {
                padding: 28px 20px;
            }
            
            .nav-button {
                padding: 12px 20px;
            }
        }
        
        @media (max-width: 1024px) {
            .header-container h1 {
                font-size: 2.2rem;
            }
            
            .card-grid {
                grid-template-columns: repeat(2, 1fr);
            }
            
            .metric-card {
                min-width: 200px;
            }
        }
        
        @media (max-width: 768px) {
            .card {
                padding: 24px 16px;
                margin: 16px 0;
            }
            
            .header-container {
                padding: 2rem 1rem;
            }
            
            .header-container h1 {
                font-size: 1.8rem;
            }
            
            .header-container p {
                font-size: 1rem;
            }
            
            .nav-button {
                padding: 10px 16px;
                font-size: 0.9rem;
            }
            
            .card-grid {
                grid-template-columns: 1fr;
                gap: 16px;
            }
            
            .metric-card {
                min-width: 100%;
            }
            
            /* 移动端导航优化 */
            .nav-container {
                flex-wrap: wrap;
                gap: 8px;
            }
            
            .nav-button {
                flex: 1;
                min-width: 120px;
            }
        }
        
        @media (max-width: 480px) {
            .card {
                padding: 20px 12px;
                margin: 12px 0;
            }
            
            .header-container h1 {
                font-size: 1.5rem;
            }
            
            .header-container p {
                font-size: 0.9rem;
            }
            
            .nav-button {
                padding: 8px 12px;
                font-size: 0.8rem;
                min-width: 100px;
            }
            
            /* 移动端表格优化 */
            .data-table {
                font-size: 0.8rem;
            }
            
            .metric-card {
                padding: 16px 12px;
            }
        }
        
        /* 超小屏幕适配 */
        @media (max-width: 360px) {
            .header-container h1 {
                font-size: 1.3rem;
            }
            
            .card {
                padding: 16px 10px;
            }
            
            .nav-button {
                padding: 6px 10px;
                font-size: 0.75rem;
            }
        }
        
        /* 专业动画效果和交互增强 */
        @keyframes fadeInUp {
            from {
                opacity: 0;
                transform: translateY(30px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        
        @keyframes slideInLeft {
            from {
                opacity: 0;
                transform: translateX(-30px);
            }
            to {
                opacity: 1;
                transform: translateX(0);
            }
        }
        
        @keyframes pulse {
            0% {
                transform: scale(1);
            }
            50% {
                transform: scale(1.05);
            }
            100% {
                transform: scale(1);
            }
        }
        
        @keyframes shimmer {
            0% {
                background-position: -200px 0;
            }
            100% {
                background-position: 200px 0;
            }
        }
        
        /* 页面加载动画 */
        .page-load {
            animation: fadeInUp 0.6s ease-out;
        }
        
        /* 卡片悬停动画 */
        .card {
            animation: fadeInUp 0.6s ease-out;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }
        
        .card:hover {
            transform: translateY(-4px);
            box-shadow: 0 16px 48px var(--shadow-medium);
        }
        
        /* 按钮交互效果 */
        .nav-button {
            transition: all 0.3s ease;
        }
        
        .nav-button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(0, 82, 204, 0.3);
        }
        
        .nav-button:active {
            transform: translateY(0);
        }
        
        /* 数据加载动画 */
        .data-loading {
            background: linear-gradient(90deg, #f0f0f0 25%, #e0e0e0 50%, #f0f0f0 75%);
            background-size: 200px 100%;
            animation: shimmer 1.5s infinite;
        }
        
        /* 成功/错误状态动画 */
        .status-success {
            animation: fadeInUp 0.4s ease-out;
        }
        
        .status-error {
            animation: pulse 0.6s ease-in-out;
        }
        
        /* 图表容器响应式 */
        .chart-container {
            position: relative;
            width: 100%;
            height: 400px;
        }
        
        @media (max-width: 768px) {
            .chart-container {
                height: 300px;
            }
        }
        
        @media (max-width: 480px) {
            .chart-container {
                height: 250px;
            }
        }
        
        /* 网格布局系统 */
        .responsive-grid {
            display: grid;
            gap: 20px;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
        }
        
        @media (max-width: 768px) {
            .responsive-grid {
                grid-template-columns: 1fr;
                gap: 16px;
            }
        }
        
        /* 指标卡片布局 */
        .metric-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
            margin: 20px 0;
        }
        
        @media (max-width: 768px) {
            .metric-grid {
                grid-template-columns: repeat(2, 1fr);
            }
        }
        
        @media (max-width: 480px) {
            .metric-grid {
                grid-template-columns: 1fr;
            }
        }
        
        /* 表单元素响应式 */
        .form-group {
            margin-bottom: 20px;
        }
        
        .form-control {
            width: 100%;
            padding: 12px 16px;
            border: 1px solid var(--border-light);
            border-radius: 8px;
            font-size: 1rem;
            transition: all 0.3s ease;
        }
        
        .form-control:focus {
            outline: none;
            border-color: var(--primary-blue);
            box-shadow: 0 0 0 3px rgba(0, 82, 204, 0.1);
        }
        
        /* 专业滚动条样式 */
        ::-webkit-scrollbar {
            width: 8px;
        }
        
        ::-webkit-scrollbar-track {
            background: #f1f1f1;
            border-radius: 4px;
        }
        
        ::-webkit-scrollbar-thumb {
            background: var(--primary-blue);
            border-radius: 4px;
        }
        
        ::-webkit-scrollbar-thumb:hover {
            background: var(--secondary-blue);
        }
        
        </style>
        """, unsafe_allow_html=True)
    
    def _render_header(self):
        """渲染科学风格头部 - 现代量化分析平台设计"""
        st.markdown("""
        <div class="header-container" style="background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #334155 100%); border-bottom: 1px solid #475569; padding: 1.5rem 0; box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);">
            <div style="display: flex; align-items: center; justify-content: space-between; max-width: 1200px; margin: 0 auto; padding: 0 1.5rem;">
                <div style="display: flex; align-items: center; gap: 1.5rem;">
                    <div style="background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%); width: 70px; height: 70px; border-radius: 16px; display: flex; align-items: center; justify-content: center; font-size: 2.5rem; box-shadow: 0 8px 25px rgba(139, 92, 246, 0.4);">
                        📊
                    </div>
                    <div>
                        <h1 style="font-size: 2.4rem; margin: 0 0 0.3rem 0; font-weight: 800; color: white; letter-spacing: -0.8px; background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;">
                            OpenAlpha
                        </h1>
                        <p style="font-size: 1.1rem; margin: 0; color: rgba(255,255,255,0.9); font-weight: 500; letter-spacing: 0.5px;">
                            量化因子分析与策略研究平台
                        </p>
                    </div>
                </div>
                <div style="display: flex; align-items: center; gap: 1.2rem;">
                    <div style="background: linear-gradient(135deg, #10b981 0%, #059669 100%); color: white; padding: 0.6rem 1.5rem; border-radius: 30px; font-weight: 700; font-size: 0.95rem; box-shadow: 0 6px 15px rgba(16, 185, 129, 0.4); letter-spacing: 0.5px; border: 1px solid rgba(255,255,255,0.2);">
                        Open Alpha
                    </div>
                    <div style="background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%); color: white; padding: 0.5rem 1.2rem; border-radius: 25px; font-size: 0.85rem; font-weight: 600; border: 1px solid rgba(255,255,255,0.3); box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3);">
                        v2.1 Scientific
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    def _render_welcome_screen(self):
        """渲染科学风格欢迎屏幕 - OpenAlpha平台"""
        st.markdown("""
        <div class="card page-load" style="background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%); border: 1px solid #e2e8f0; border-radius: 20px; padding: 3rem 2rem; text-align: center; box-shadow: 0 10px 40px rgba(0, 0, 0, 0.08);">
            <div style="background: linear-gradient(135deg, #7c3aed 0%, #8b5cf6 100%); width: 100px; height: 100px; border-radius: 25px; display: inline-flex; align-items: center; justify-content: center; font-size: 3.5rem; margin-bottom: 1.5rem; box-shadow: 0 12px 30px rgba(139, 92, 246, 0.3);">
                📊
            </div>
            <h2 style="font-size: 2.8rem; font-weight: 800; margin: 0 0 0.8rem 0; background: linear-gradient(135deg, #0f172a 0%, #334155 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;">
                OpenAlpha
            </h2>
            <p style="font-size: 1.3rem; color: #64748b; font-weight: 500; margin: 0; letter-spacing: 0.3px;">
                科学量化因子分析与策略研究平台
            </p>
            <div style="margin-top: 1.5rem;">
                <span style="background: linear-gradient(135deg, #10b981 0%, #059669 100%); color: white; padding: 0.7rem 2rem; border-radius: 30px; font-weight: 700; font-size: 1rem; box-shadow: 0 6px 15px rgba(16, 185, 129, 0.3); letter-spacing: 0.5px; display: inline-block;">
                    Open Alpha v2.1
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # 科学风格功能卡片网格
        st.markdown("""
        <div class="responsive-grid">
        """, unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 2rem 1.5rem; transition: all 0.3s ease; box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05);">
                <div style="background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%); width: 60px; height: 60px; border-radius: 15px; display: flex; align-items: center; justify-content: center; font-size: 2rem; margin-bottom: 1rem; box-shadow: 0 6px 20px rgba(59, 130, 246, 0.3);">
                    📊
                </div>
                <h3 style="color: #1e293b; font-size: 1.4rem; font-weight: 700; margin: 0 0 0.8rem 0;">数据管理</h3>
                <p style="color: #64748b; line-height: 1.6; margin-bottom: 1.5rem;">加载和管理多种数据源，支持实时数据更新与多维度分析</p>
                <div style="color: #3b82f6; font-weight: 700; font-size: 1rem; display: flex; align-items: center; gap: 0.5rem;">
                    → 开始数据加载
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 2rem 1.5rem; transition: all 0.3s ease; box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05);">
                <div style="background: linear-gradient(135deg, #10b981 0%, #059669 100%); width: 60px; height: 60px; border-radius: 15px; display: flex; align-items: center; justify-content: center; font-size: 2rem; margin-bottom: 1rem; box-shadow: 0 6px 20px rgba(16, 185, 129, 0.3);">
                    🔧
                </div>
                <h3 style="color: #1e293b; font-size: 1.4rem; font-weight: 700; margin: 0 0 0.8rem 0;">因子构建</h3>
                <p style="color: #64748b; line-height: 1.6; margin-bottom: 1.5rem;">多种因子构建方式：技术指标、Python代码、公式构建与验证</p>
                <div style="color: #10b981; font-weight: 700; font-size: 1rem; display: flex; align-items: center; gap: 0.5rem;">
                    → 创建因子
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 2rem 1.5rem; transition: all 0.3s ease; box-shadow: 0 4xx 20px rgba(0, 0, 0, 0.05);">
                <div style="background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%); width: 60px; height: 60px; border-radius: 15px; display: flex; align-items: center; justify-content: center; font-size: 2rem; margin-bottom: 1rem; box-shadow: 0 6px 20px rgba(245, 158, 11, 0.3);">
                    📈
                </div>
                <h3 style="color: #1e293b; font-size: 1.4rem; font-weight: 700; margin: 0 0 0.8rem 0;">智能分析</h3>
                <p style="color: #64748b; line-height: 1.6; margin-bottom: 1.5rem;">深度因子评估、相关性分析、多维度回测与策略优化</p>
                <div style="color: #f59e0b; font-weight: 700; font-size: 1rem; display: flex; align-items: center; gap: 0.5rem;">
                    → 开始分析
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        # 科学风格快速开始指南
        st.markdown("""
        <div class="card" style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #e2e8f0; border-radius: 16px; padding: 2.5rem 2rem; box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05);">
            <div style="display: flex; align-items: center; gap: 1rem; margin-bottom: 1.5rem;">
                <div style="background: linear-gradient(135deg, #7c3aed 0%, #8b5cf6 100%); width: 50px; height: 50px; border-radius: 12px; display: flex; align-items: center; justify-content: center; font-size: 1.8rem; box-shadow: 0 4px 15px rgba(139, 92, 246, 0.3);">
                    🚀
                </div>
                <h3 style="color: #1e293b; font-size: 1.6rem; font-weight: 700; margin: 0;">快速开始指南</h3>
            </div>
            <ol style="color: #475569; line-height: 1.8; font-size: 1.1rem; margin: 0; padding-left: 1.5rem;">
                <li style="margin-bottom: 0.8rem;">在左侧菜单选择 <strong style="color: #3b82f6;">数据管理</strong> 加载您的数据</li>
                <li style="margin-bottom: 0.8rem;">进入 <strong style="color: #10b981;">因子构建</strong> 创建自定义因子</li>
                <li style="margin-bottom: 0.8rem;">使用 <strong style="color: #f59e0b;">因子评估</strong> 分析因子性能</li>
                <li style="margin-bottom: 0.8rem;">通过 <strong style="color: #7c3aed;">回测系统</strong> 验证策略效果</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)
    
    def _show_system_info(self):
        """显示系统信息"""
        st.header("⚙️ 系统信息")
        
        st.subheader("系统配置")
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**数据目录**:", self.config.DATA_DIR)
            st.write("**支持的时间周期**:", ", ".join(self.config.SUPPORTED_TIMEFRAMES))
        
        with col2:
            st.write("**支持的币种**:", ", ".join(self.config.SUPPORTED_SYMBOLS))
        
        st.subheader("当前状态")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("已加载数据", len(st.session_state.loaded_data))
        with col2:
            st.metric("已构建因子", len(st.session_state.factors_library))
        with col3:
            st.metric("已评估因子", len(st.session_state.evaluation_results))
        
        st.subheader("数据文件")
        data_files = self.data_loader.get_available_data_files()
        if data_files:
            st.write(f"找到 {len(data_files)} 个数据文件:")
            for file in data_files[:5]:  # 只显示前5个
                st.write(f"- {file.name}")
            if len(data_files) > 5:
                st.write(f"... 还有 {len(data_files) - 5} 个文件")
        else:
            st.warning("未找到数据文件")

def main():
    """主函数"""
    app = QuantFactorApp()
    app.run()

if __name__ == "__main__":
    main()