# 量化因子分析平台使用指南

## 🎯 快速入门

### 第一步：启动平台

#### 方式1：Web界面（推荐）
```bash
streamlit run ui/app.py
```
访问 http://localhost:8501 打开平台界面

#### 方式2：命令行界面
```bash
python main.py
```

### 第二步：创建新项目
1. 在Web界面中点击"新建项目"
2. 输入项目名称和描述
3. 选择要分析的时间周期和币种
4. 点击"创建项目"

### 第三步：加载数据
- 系统自动加载data目录下的数据
- 支持的数据格式：.feather
- 数据应包含OHLCV字段：open, high, low, close, volume

## 📊 因子分析流程

### 1. 因子构建

#### 使用预定义因子
在因子构建界面选择：
- **技术指标类**: MA, RSI, MACD, Bollinger Bands等
- **统计类**: 动量、波动率、偏度等
- **量价类**: 成交量相关指标

#### 创建自定义因子
```python
# 示例：创建简单的动量因子
from factor_building.base import Factor

class MomentumFactor(Factor):
    def __init__(self, lookback_period=10):
        super().__init__()
        self.lookback_period = lookback_period
        self.name = f"Momentum_{lookback_period}"
    
    def calculate(self, data):
        returns = data['close'].pct_change(self.lookback_period)
        return returns
```

### 2. 因子评估

#### IC分析
- **截面IC**: 同一时间点不同资产的因子值与未来收益的相关性
- **时序IC**: 同一资产不同时间点的因子值与未来收益的相关性
- **ICIR**: IC均值的标准差比率，衡量因子稳定性

#### 评估指标
- IC均值、标准差
- ICIR值
- 显著性检验（t检验）
- 稳定性分析（滚动窗口IC）

### 3. 因子组合

#### 权重策略
- **等权重**: 所有因子权重相等
- **IC加权**: 根据IC值分配权重
- **优化加权**: 使用均值-方差优化

#### 组合构建
```python
# 示例：构建多因子组合
from factor_analysis.combination import FactorCombination

combination = FactorCombination()
combination.add_factor(factor1, weight=0.3)
combination.add_factor(factor2, weight=0.4)
combination.add_factor(factor3, weight=0.3)
```

## 🔄 回测流程

### 1. 回测参数设置

#### 基本参数
- **初始资金**: 默认100,000 USDT
- **交易成本**: 默认0.001（千分之一）
- **再平衡频率**: 日/周/月
- **持仓限制**: 最大持仓比例、最小交易量等

#### 策略参数
- **因子权重**: 等权重/IC加权/优化加权
- **调仓规则**: 定期调仓/信号触发调仓
- **风险控制**: 止损、止盈、仓位控制

### 2. 回测执行

#### 单因子回测
```python
from backtesting.engine import BacktestEngine

engine = BacktestEngine()
result = engine.run_single_factor(factor, params)
```

#### 多因子回测
```python
result = engine.run_multi_factor(combination, params)
```

### 3. 绩效分析

#### 收益指标
- 年化收益率
- 累计收益率
- 胜率

#### 风险指标
- 年化波动率
- 最大回撤
- 夏普比率
- 索提诺比率

#### 其他指标
- 信息比率
- 卡玛比率
- 盈亏比

## 📈 可视化分析

### 1. 因子分析图表

#### IC序列图
- 展示因子IC随时间的变化
- 识别因子的稳定性和周期性

#### IC分布直方图
- 分析IC值的分布特征
- 判断因子预测能力的稳定性

#### 因子相关性热力图
- 展示不同因子之间的相关性
- 避免多重共线性问题

### 2. 回测结果图表

#### 净值曲线
- 策略净值 vs 基准净值
- 识别策略的超额收益

#### 回撤曲线
- 展示最大回撤发生的时间和幅度
- 评估策略的风险控制能力

#### 绩效对比图
- 多个策略的绩效指标对比
- 便于策略选择和优化

## 📋 报告生成

### 1. 因子评估报告

#### 报告内容
- 因子基本信息
- IC分析结果
- 有效性检验
- 稳定性评估

#### 导出格式
- HTML（交互式）
- PDF（打印版）
- JSON（数据格式）

### 2. 回测报告

#### 报告内容
- 策略参数设置
- 绩效指标汇总
- 风险分析
- 交易统计

#### 可视化组件
- 嵌入交互式图表
- 支持图表导出

## 🗂️ 因子库管理

### 1. 因子存储

#### 存储格式
- 因子代码
- 参数设置
- 历史表现
- 元数据信息

#### 版本控制
- 支持因子版本管理
- 记录修改历史
- 支持版本回滚

### 2. 因子评分

#### 评分维度
- 预测能力（ICIR）
- 稳定性（IC标准差）
- 实用性（交易频率）
- 风险调整收益

#### 综合评分
- 加权计算各维度得分
- 生成因子排名
- 支持自定义权重

### 3. 因子筛选

#### 筛选条件
- ICIR阈值
- 显著性水平
- 稳定性要求
- 交易频率限制

## 🔧 高级功能

### 1. 参数优化

#### 网格搜索
```python
from factor_analysis.optimization import ParameterOptimizer

optimizer = ParameterOptimizer()
best_params = optimizer.grid_search(factor_class, param_grid, data)
```

#### 遗传算法
```python
best_params = optimizer.genetic_algorithm(factor_class, data)
```

### 2. 风险模型

#### 风险因子
- 市场风险
- 规模风险
- 价值风险
- 动量风险

#### 风险调整
- 因子收益的风险调整
- 组合的风险暴露控制

### 3. 机器学习集成

#### 特征工程
- 使用机器学习方法构建因子
- 非线性关系挖掘

#### 模型预测
- 集成学习预测收益
- 深度学习因子构建

## 💡 最佳实践

### 1. 数据质量检查
- 检查数据完整性
- 处理异常值和缺失值
- 验证数据一致性

### 2. 因子有效性验证
- 避免数据窥探偏差
- 使用样本外测试
- 考虑交易成本

### 3. 风险控制
- 设置合理的止损点
- 控制单次交易风险
- 分散投资组合

### 4. 绩效评估
- 使用多个评估指标
- 考虑市场环境
- 与基准比较

## 🐛 常见问题

### Q: 数据加载失败怎么办？
A: 检查数据文件格式和路径，确保文件为.feather格式且位于data目录下

### Q: 因子计算速度慢怎么办？
A: 启用并行计算，调整计算窗口大小，使用数据缓存

### Q: 回测结果不理想怎么办？
A: 检查因子有效性，调整参数设置，考虑市场环境因素

### Q: 如何导出分析结果？
A: 使用报告生成功能，支持HTML、PDF、JSON多种格式

## 📞 技术支持

如遇技术问题，请：
1. 检查系统测试是否通过：`python test_system.py`
2. 查看日志文件了解详细错误信息
3. 确保所有依赖包正确安装
4. 验证数据文件格式和完整性