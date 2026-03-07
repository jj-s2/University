"""
验证优化后的LSTM模型与现有系统的兼容性
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np

def verify_compatibility():
    """验证新模型与现有系统的兼容性"""
    print(f"\n{'='*80}")
    print("验证优化模型与现有系统的兼容性")
    print(f"{'='*80}\n")
    
    # 测试1: 加载优化模型
    print("测试 1: 加载优化模型...")
    try:
        from lstm_climate_predictor.predictor import ClimatePredictor
        
        predictor = ClimatePredictor(
            model_path='./climate_models/lstm_optimized_20260304_020433/best_model.pth',
            scaler_path='./climate_models/lstm_optimized_20260304_020433/scalers.pkl'
        )
        print("✓ 优化模型加载成功")
    except Exception as e:
        print(f"✗ 优化模型加载失败: {e}")
        return False
    
    # 测试2: 进行气候预测
    print("\n测试 2: 进行气候预测...")
    try:
        import pandas as pd
        from lstm_climate_predictor.data_processor import ClimateDataProcessor
        
        # 加载数据
        processor = ClimateDataProcessor(
            file_path='zhangjiakou_hourly_meteorological_data_2023.xlsx',
            sequence_length=24,
            prediction_horizon=24
        )
        processor.load_data()
        processor.engineer_features()
        
        # 使用最近24小时数据进行预测
        recent_data = processor.df.iloc[-48:-24]
        pred_df = predictor.predict_from_dataframe(recent_data)
        
        print("✓ 气候预测成功")
        print(f"  预测结果形状: {pred_df.shape}")
        print(f"  预测列: {pred_df.columns.tolist()}")
    except Exception as e:
        print(f"✗ 气候预测失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 测试3: 转换为PPO格式
    print("\n测试 3: 转换为PPO输入格式...")
    try:
        predictions = predictor.convert_to_ppo_format(
            pred_df[predictor.target_columns].values
        )
        
        print("✓ PPO格式转换成功")
        print(f"  WT_norm形状: {predictions['wt_norm'].shape}")
        print(f"  PV_norm形状: {predictions['pv_norm'].shape}")
        print(f"  Load_norm形状: {predictions['load_norm'].shape}")
    except Exception as e:
        print(f"✗ PPO格式转换失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 测试4: 集成系统测试
    print("\n测试 4: 集成系统测试...")
    try:
        from integrated_microgrid_system.system_core import IntegratedMicrogridSystem, SystemConfig
        
        config = SystemConfig(
            ppo_model_path="models/scheme2/best/best_model.zip",
            lstm_model_path="./climate_models/lstm_optimized_20260304_020433/best_model.pth",
            lstm_scaler_path="./climate_models/lstm_optimized_20260304_020433/scalers.pkl"
        )
        
        system = IntegratedMicrogridSystem(config)
        print("✓ 集成系统创建成功")
        
        # 测试预测
        predictions = system.predict_climate()
        if predictions:
            print("✓ 集成系统气候预测成功")
            print(f"  风电预测范围: [{predictions['wt'].min():.3f}, {predictions['wt'].max():.3f}] MW")
            print(f"  光伏预测范围: [{predictions['pv'].min():.3f}, {predictions['pv'].max():.3f}] MW")
            print(f"  负荷预测范围: [{predictions['load'].min():.3f}, {predictions['load'].max():.3f}] MW")
        
        # 测试调度决策
        observation = system.get_observation()
        if observation is not None:
            action = system.get_scheduling_action(observation)
            print("✓ 调度决策生成成功")
            print(f"  动作: {action}")
            print(f"  观测维度: {observation.shape}")
    except Exception as e:
        print(f"✗ 集成系统测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 测试5: 端到端仿真
    print("\n测试 5: 端到端仿真测试...")
    try:
        history = system.run_simulation(n_hours=24)
        print(f"✓ 24小时仿真完成")
        print(f"  仿真步数: {len(history)}")
        
        # 检查仿真结果
        if len(history) == 24:
            print("✓ 仿真结果完整")
        else:
            print(f"! 仿真结果不完整: {len(history)}/24")
        
        # 检查调度决策
        avg_dg = np.mean([h['p_dg'] for h in history])
        avg_soc = np.mean([h['soc'] for h in history])
        print(f"  平均柴油机功率: {avg_dg:.3f} MW")
        print(f"  平均SOC: {avg_soc:.3f}")
        
    except Exception as e:
        print(f"✗ 端到端仿真测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print(f"\n{'='*80}")
    print("✓ 所有兼容性测试通过!")
    print(f"{'='*80}\n")
    
    return True

def main():
    """主函数"""
    success = verify_compatibility()
    
    if success:
        print("\n结论: 优化后的LSTM模型与现有系统完全兼容，可以无缝替换基线模型。")
    else:
        print("\n结论: 兼容性测试发现问题，需要进一步调试。")
    
    return success

if __name__ == '__main__':
    main()
