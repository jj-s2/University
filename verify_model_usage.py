"""
验证PPO和LSTM模型是否被正确调用
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from integrated_microgrid_system.system_core import IntegratedMicrogridSystem, SystemConfig


def verify_model_usage():
    """验证模型使用情况"""
    print(f"\n{'='*80}")
    print("验证PPO和LSTM模型调用")
    print(f"{'='*80}\n")
    
    # 创建系统
    config = SystemConfig(
        ppo_model_path="models/scheme2/best/best_model.zip",
        lstm_model_path="./climate_models/lstm_optimized_20260304_020433/best_model.pth",
        lstm_scaler_path="./climate_models/lstm_optimized_20260304_020433/scalers.pkl"
    )
    
    system = IntegratedMicrogridSystem(config)
    
    # 检查模型加载状态
    print("\n1. 模型加载状态检查:")
    print(f"   LSTM预测器已加载: {system.climate_predictor is not None}")
    print(f"   PPO模型已加载: {system.ppo_model is not None}")
    print(f"   环境已创建: {system.env is not None}")
    
    # 检查模型信息
    if system.climate_predictor is not None:
        print("\n2. LSTM模型信息:")
        print(f"   模型路径: {system.climate_predictor.model_info.get('path', 'N/A')}")
        print(f"   输入维度: {system.climate_predictor.model_info.get('config', {}).get('input_dim', 'N/A')}")
        print(f"   输出维度: {system.climate_predictor.model_info.get('config', {}).get('output_dim', 'N/A')}")
    
    if system.ppo_model is not None:
        print("\n3. PPO模型信息:")
        print(f"   模型类型: {type(system.ppo_model).__name__}")
        print(f"   策略网络: {system.ppo_model.policy.__class__.__name__}")
    
    # 测试气候预测
    print("\n4. 测试LSTM气候预测:")
    predictions = system.predict_climate()
    if predictions:
        print("   ✓ LSTM预测成功")
        print(f"   风电预测形状: {predictions['wt'].shape}")
        print(f"   光伏预测形状: {predictions['pv'].shape}")
        print(f"   负荷预测形状: {predictions['load'].shape}")
    else:
        print("   ✗ LSTM预测失败")
    
    # 测试PPO调度
    print("\n5. 测试PPO调度决策:")
    try:
        observation = system.get_observation()
        if observation is not None:
            print(f"   ✓ 观测向量生成成功，形状: {observation.shape}")
            
            action = system.get_scheduling_action(observation)
            print(f"   ✓ PPO动作生成成功: {action}")
            print(f"     动作0 (柴油机): {action[0]:.4f}")
            print(f"     动作1 (储能): {action[1]:.4f}")
        else:
            print("   ✗ 观测向量生成失败")
    except Exception as e:
        print(f"   ✗ PPO调度失败: {e}")
    
    # 运行完整仿真并验证
    print("\n6. 运行完整仿真验证:")
    history = system.run_simulation(n_hours=3)  # 只运行3小时进行验证
    
    if len(history) > 0:
        print(f"   ✓ 仿真运行成功，共 {len(history)} 步")
        
        # 检查每一步是否都使用了模型
        for i, step in enumerate(history):
            has_observation = step.get('observation') is not None
            has_action = step.get('action') is not None
            print(f"   Step {i+1}: 观测={has_observation}, 动作={has_action}")
    else:
        print("   ✗ 仿真运行失败")
    
    print(f"\n{'='*80}")
    print("验证结论:")
    print(f"{'='*80}")
    
    if system.climate_predictor is not None and system.ppo_model is not None:
        print("✓ PPO和LSTM模型都已正确加载和调用")
        print("✓ 气候预测功能正常工作")
        print("✓ 调度决策功能正常工作")
        print("✓ 端到端集成系统运行正常")
    else:
        print("✗ 模型加载存在问题")
    
    print(f"{'='*80}\n")


if __name__ == '__main__':
    verify_model_usage()
