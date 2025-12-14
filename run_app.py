"""
量化因子分析平台 - 主运行脚本
"""

import sys
import os

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def main():
    """主函数"""
    print("🚀 启动量化因子分析平台...")
    
    try:
        # 导入配置
        import config
        print("✅ 配置模块加载成功")
        
        # 检查数据目录
        data_dir = config.settings.DATA_DIR
        print(f"数据目录: {data_dir}")
        
        if not data_dir.exists():
            print("⚠️  数据目录不存在，请确保数据文件位于 data/ 目录下")
            return
        
        # 列出数据文件
        data_files = list(data_dir.glob("*.feather"))
        print(f"找到 {len(data_files)} 个数据文件")
        
        if not data_files:
            print("⚠️  数据目录中没有找到.feather文件")
            print("请确保数据文件已正确放置")
            return
        
        # 显示可用数据文件
        print("\n📊 可用数据文件:")
        for i, file in enumerate(data_files[:5], 1):
            print(f"  {i}. {file.name}")
        if len(data_files) > 5:
            print(f"  ... 还有 {len(data_files) - 5} 个文件")
        
        # 测试数据加载
        try:
            from data_processing.loader import DataLoader
            loader = DataLoader()
            print("✅ 数据加载器初始化成功")
            
            # 测试加载第一个文件
            sample_file = data_files[0]
            data = loader.load_feather_data(str(sample_file))
            print(f"✅ 数据加载测试成功，共 {len(data)} 条记录")
            
        except Exception as e:
            print(f"❌ 数据加载测试失败: {e}")
            return
        
        # 测试因子构建
        try:
            from factor_building.factory import FactorFactory
            factory = FactorFactory()
            print("✅ 因子工厂初始化成功")
            
            # 获取可用因子
            factors = factory.get_available_factors()
            print(f"✅ 可用因子类型: {list(factors.keys())}")
            
        except Exception as e:
            print(f"❌ 因子构建测试失败: {e}")
            return
        
        # 测试因子分析
        try:
            from factor_analysis.evaluator import FactorEvaluator
            evaluator = FactorEvaluator()
            print("✅ 因子评估器初始化成功")
            
        except Exception as e:
            print(f"❌ 因子分析测试失败: {e}")
            return
        
        # 测试回测引擎
        try:
            from backtesting.engine import BacktestEngine
            engine = BacktestEngine()
            print("✅ 回测引擎初始化成功")
            
        except Exception as e:
            print(f"❌ 回测引擎测试失败: {e}")
            return
        
        # 测试用户界面
        try:
            from ui.app import QuantFactorApp
            app = QuantFactorApp()
            print("✅ 用户界面初始化成功")
            
        except Exception as e:
            print(f"❌ 用户界面测试失败: {e}")
            return
        
        print("\n🎉 所有模块测试通过！系统可以正常运行。")
        print("\n📋 下一步操作:")
        print("1. 运行 'python main.py' 启动命令行界面")
        print("2. 运行 'streamlit run ui/app.py' 启动Web界面")
        print("3. 查看 data/ 目录下的数据文件")
        print("4. 开始构建因子和进行回测分析")
        
    except Exception as e:
        print(f"❌ 系统启动失败: {e}")
        print("\n🔧 故障排除建议:")
        print("1. 确保所有依赖包已安装: pip install -r requirements.txt")
        print("2. 检查数据文件是否位于 data/ 目录")
        print("3. 检查配置文件是否正确")

if __name__ == "__main__":
    main()