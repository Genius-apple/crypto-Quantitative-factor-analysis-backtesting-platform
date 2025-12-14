# 量化因子分析回测平台

一个高质量、可交互式的量化因子分析回测平台，专为加密货币数据分析设计。

## 🚀 功能特性

### 核心功能模块
- **数据管理**: 支持多时间周期、多币种的加密货币数据加载和预处理
- **因子构建**: 提供Python编程接口，支持自定义因子和公式构建
- **因子评估**: 计算IC、ICIR等指标，进行因子有效性检验
- **回测系统**: 支持单因子和多因子组合回测，计算关键绩效指标
- **可视化**: 生成交互式图表，包括IC序列、净值曲线、相关性热力图等
- **报告生成**: 自动生成PDF、HTML格式的因子评估和回测报告
- **因子库管理**: 实现因子存储、评分、排名和版本控制

### 技术特点
- 模块化架构设计，代码结构清晰
- 支持并行计算，性能优化
- 基于Streamlit的交互式Web界面
- 完整的项目管理和用户操作日志

## 📋 系统要求

### 环境要求
- Python 3.8+
- Windows/Linux/macOS

### 依赖包
所有依赖包已在requirements.txt中定义，包括：
- pandas, numpy, scipy
- plotly, streamlit
- statsmodels, scikit-learn
- ta-lib, pyfolio, pyarrow

## 🛠️ 安装和配置

### 1. 环境准备
```bash
# 激活虚拟环境（如果使用）
myenv\Scripts\activate  # Windows
source myenv/bin/activate  # Linux/macOS
```

### 2. 依赖安装
```bash
pip install -r requirements.txt
```

### 3. 数据准备
确保数据文件位于`data/`目录下，格式为`.feather`文件。

## 🎯 快速开始

### 方式一：命令行界面
```bash
python main.py
```

### 方式二：Web界面（推荐）
```bash
streamlit run ui/app.py
```

## 📊 使用指南

### 1. 数据管理
- 系统自动加载`data/`目录下的所有数据文件
- 支持的时间周期：1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 12h, 1d, 1w, 1Mo
- 支持的币种：BTC_USDT, ETH_USDT, ADA_USDT, DOT_USDT, LINK_USDT

### 2. 因子构建
#### 预定义因子
- 移动平均线（MA）
- 相对强弱指数（RSI）
- MACD指标
- 布林带（Bollinger Bands）
- 动量指标
- 波动率指标

#### 自定义因子
```python
from factor_building.base import Factor

class MyCustomFactor(Factor):
    def __init__(self, param1, param2):
        super().__init__()
        self.param1 = param1
        self.param2 = param2
    
    def calculate(self, data):
        # 实现因子计算逻辑
        return result
```

### 3. 因子评估
- 截面IC和时序IC计算
- ICIR（信息系数比率）
- 因子有效性检验
- 稳定性分析

### 4. 回测系统
- 单因子回测
- 多因子组合回测
- 支持等权重、IC加权、优化加权等策略
- 计算夏普比率、最大回撤、年化收益等指标

### 5. 可视化分析
- 因子IC序列图
- 净值曲线和回撤曲线
- 因子相关性热力图
- 绩效指标对比图

## 📁 项目结构

```
IC值计算/
├── main.py                 # 主程序入口
├── config.py              # 系统配置
├── test_system.py         # 系统测试脚本
├── requirements.txt       # 依赖包列表
├── data/                  # 数据目录
├── data_processing/       # 数据处理模块
├── factor_building/       # 因子构建模块
├── factor_analysis/       # 因子分析模块
├── backtesting/           # 回测系统模块
├── visualization/         # 可视化模块
├── reporting/             # 报告生成模块
├── factor_library/        # 因子库管理模块
└── ui/                    # 用户界面模块
```

## 🔧 配置说明

### 主要配置参数
在`config.py`中可调整：
- 数据目录路径
- 支持的时间周期和币种
- 因子分析参数（IC计算窗口、显著性水平等）
- 回测参数（初始资金、交易成本、再平衡频率等）
- 可视化参数（图表尺寸、颜色主题等）

## 📈 性能优化

### 数据缓存
- 使用内存缓存优化数据加载性能
- 支持增量数据更新

### 并行计算
- 因子计算支持多进程并行
- 回测过程可并行化处理

## 🐛 故障排除

### 常见问题
1. **导入错误**: 确保项目根目录在Python路径中
2. **数据加载失败**: 检查数据文件格式和路径
3. **依赖包缺失**: 运行`pip install -r requirements.txt`

### 测试系统
运行测试脚本验证系统功能：
```bash
python test_system.py
```

## 📄 许可证

本项目仅供学习和研究使用。

## 🤝 贡献

欢迎提交Issue和Pull Request来改进这个平台。

## 📞 支持

如有问题，请检查：
1. 系统测试是否通过
2. 依赖包是否完整安装
3. 数据文件格式是否正确