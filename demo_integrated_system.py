"""
集成微电网系统演示脚本
展示LSTM气候预测 + PPO调度决策的完整流程
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from lstm_climate_predictor.predictor import ClimatePredictor
from lstm_climate_predictor.data_processor import ClimateDataProcessor
from stable_baselines3 import PPO
from environments.microgrid_env import MicroGridEnv
from data.data_generator import MicroGridDataGenerator


def demo_climate_prediction():
    """演示LSTM气候预测"""
    print(f"\n{'='*70}")
    print("演示 1: LSTM气候预测")
    print(f"{'='*70}\n")
    
    # 加载预测器
    model_path = './climate_models/lstm_20260304_015459/best_model.pth'
    scaler_path = './climate_models/lstm_20260304_015459/scalers.pkl'
    
    predictor = ClimatePredictor(model_path=model_path, scaler_path=scaler_path)
    
    # 加载原始气象数据并进行特征工程
    print("加载并处理气象数据...")
    processor = ClimateDataProcessor(
        file_path='zhangjiakou_hourly_meteorological_data_2023.xlsx',
        sequence_length=24,
        prediction_horizon=24
    )
    processor.load_data()
    processor.engineer_features()
    
    # 使用最近24小时的数据进行预测
    recent_data = processor.df.iloc[-48:-24]  # 取24小时历史数据
    
    # 获取特征列
    feature_cols = [col for col in processor.CORE_FEATURES + processor.TIME_FEATURES + 
                   ['Total_Irradiance', 'Temp_Dewpoint_Diff', 'WindSpeed_Ratio_50_10', 'WindSpeed_Ratio_100_50']
                   if col in processor.df.columns]
    
    print(f"输入数据形状: {len(recent_data)} 行 x {len(feature_cols)} 列")
    
    # 进行预测
    pred_df = predictor.predict_from_dataframe(recent_data)
    predictions = predictor.convert_to_ppo_format(
        pred_df[predictor.target_columns].values
    )
    
    print("\n预测结果摘要:")
    print(f"  风电功率: 均值={predictions['wt'].mean():.3f} MW, 最大={predictions['wt'].max():.3f} MW")
    print(f"  光伏功率: 均值={predictions['pv'].mean():.3f} MW, 最大={predictions['pv'].max():.3f} MW")
    print(f"  负荷需求: 均值={predictions['load'].mean():.3f} MW, 最大={predictions['load'].max():.3f} MW")
    
    # 绘制预测结果
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))
    hours = np.arange(24)
    
    axes[0].plot(hours, predictions['wt'], 'b-', linewidth=2, marker='o')
    axes[0].set_ylabel('风电功率 (MW)')
    axes[0].set_title('LSTM预测 - 未来24小时风电功率')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(hours, predictions['pv'], 'g-', linewidth=2, marker='o')
    axes[1].set_ylabel('光伏功率 (MW)')
    axes[1].set_title('LSTM预测 - 未来24小时光伏功率')
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(hours, predictions['load'], 'r-', linewidth=2, marker='o')
    axes[2].set_xlabel('小时')
    axes[2].set_ylabel('负荷 (MW)')
    axes[2].set_title('LSTM预测 - 未来24小时负荷需求')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('./demo_climate_predictions.png', dpi=150, bbox_inches='tight')
    print(f"\n预测图已保存: ./demo_climate_predictions.png")
    plt.close()
    
    return predictions


def demo_ppo_scheduling(predictions):
    """演示PPO调度决策"""
    print(f"\n{'='*70}")
    print("演示 2: PPO调度决策")
    print(f"{'='*70}\n")
    
    # 加载PPO模型
    print("加载PPO模型...")
    ppo_model = PPO.load('models/scheme2/best/best_model.zip')
    print("  ✓ PPO模型加载成功")
    
    # 创建环境
    print("创建微电网环境...")
    data_gen = MicroGridDataGenerator('data/datasets/ZhangJiakou_Data.xlsx')
    env = MicroGridEnv(data_generator=data_gen)
    
    # 运行24小时仿真
    print("\n运行24小时调度仿真...")
    
    obs, info = env.reset()
    done = False
    history = []
    
    for hour in range(24):
        # 使用PPO模型获取动作
        action, _ = ppo_model.predict(obs, deterministic=True)
        
        # 执行动作
        obs, reward, done, truncated, info = env.step(action)
        
        # 记录
        history.append({
            'hour': hour,
            'action': action,
            'p_dg': info.get('P_DG', 0),
            'p_ch': info.get('P_ch', 0),
            'p_dis': info.get('P_dis', 0),
            'soc': info.get('SOC', 0),
            'wt': info.get('WT', 0),
            'pv': info.get('PV', 0),
            'load': info.get('Load', 0),
            'reward': reward
        })
        
        if done:
            break
    
    print(f"  完成 {len(history)} 小时仿真")
    
    # 绘制调度结果
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    
    hours = [h['hour'] for h in history]
    p_dg = [h['p_dg'] for h in history]
    soc = [h['soc'] for h in history]
    p_batt = [h['p_dis'] - h['p_ch'] for h in history]
    
    # 功率调度
    axes[0].plot(hours, p_dg, 'r-', linewidth=2, marker='o', label='柴油机')
    axes[0].plot(hours, p_batt, 'b-', linewidth=2, marker='s', label='电池')
    axes[0].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    axes[0].set_ylabel('功率 (MW)')
    axes[0].set_title('PPO调度决策 - 功率调度')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # SOC变化
    axes[1].plot(hours, soc, 'g-', linewidth=2, marker='o')
    axes[1].axhline(y=0.2, color='r', linestyle='--', alpha=0.5)
    axes[1].axhline(y=0.8, color='r', linestyle='--', alpha=0.5)
    axes[1].fill_between(hours, 0.2, 0.8, alpha=0.1, color='green')
    axes[1].set_ylabel('SOC')
    axes[1].set_ylim(0, 1)
    axes[1].set_title('PPO调度决策 - 电池SOC变化')
    axes[1].grid(True, alpha=0.3)
    
    # 可再生能源和负荷
    wt_actual = [h['wt'] for h in history]
    pv_actual = [h['pv'] for h in history]
    load_actual = [h['load'] for h in history]
    
    axes[2].plot(hours, wt_actual, 'b-', linewidth=2, marker='o', label='风电')
    axes[2].plot(hours, pv_actual, 'g-', linewidth=2, marker='s', label='光伏')
    axes[2].plot(hours, load_actual, 'r-', linewidth=2, marker='^', label='负荷')
    axes[2].set_xlabel('小时')
    axes[2].set_ylabel('功率 (MW)')
    axes[2].set_title('实际可再生能源发电与负荷')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('./demo_ppo_scheduling.png', dpi=150, bbox_inches='tight')
    print(f"调度图已保存: ./demo_ppo_scheduling.png")
    plt.close()
    
    return history


def demo_integrated_workflow():
    """演示完整集成工作流程"""
    print(f"\n{'='*70}")
    print("演示 3: 完整集成工作流程")
    print(f"{'='*70}\n")
    
    # 步骤1: LSTM预测
    print("步骤 1: LSTM气候预测")
    predictions = demo_climate_prediction()
    
    # 步骤2: PPO调度
    print("\n步骤 2: PPO调度决策")
    history = demo_ppo_scheduling(predictions)
    
    # 步骤3: 综合分析
    print("\n步骤 3: 综合分析")
    
    # 计算统计指标
    avg_dg = np.mean([h['p_dg'] for h in history])
    avg_soc = np.mean([h['soc'] for h in history])
    total_renewable = sum([h['wt'] + h['pv'] for h in history])
    total_load = sum([h['load'] for h in history])
    renewable_ratio = total_renewable / total_load * 100 if total_load > 0 else 0
    
    print(f"\n运行统计:")
    print(f"  平均柴油机功率: {avg_dg:.3f} MW")
    print(f"  平均SOC: {avg_soc:.3f}")
    print(f"  可再生能源占比: {renewable_ratio:.1f}%")
    
    # 绘制综合对比图
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('微电网集成系统 - 气候预测与调度决策', fontsize=16, fontweight='bold')
    
    hours = np.arange(24)
    
    # LSTM预测 vs 实际
    wt_actual = [h['wt'] for h in history]
    pv_actual = [h['pv'] for h in history]
    load_actual = [h['load'] for h in history]
    
    axes[0, 0].plot(hours, predictions['wt'], 'b--', linewidth=2, label='LSTM预测')
    axes[0, 0].plot(hours, wt_actual, 'b-', linewidth=2, label='实际值')
    axes[0, 0].set_ylabel('风电 (MW)')
    axes[0, 0].set_title('风电: 预测 vs 实际')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(hours, predictions['pv'], 'g--', linewidth=2, label='LSTM预测')
    axes[0, 1].plot(hours, pv_actual, 'g-', linewidth=2, label='实际值')
    axes[0, 1].set_ylabel('光伏 (MW)')
    axes[0, 1].set_title('光伏: 预测 vs 实际')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 调度决策
    p_dg = [h['p_dg'] for h in history]
    soc = [h['soc'] for h in history]
    
    axes[1, 0].plot(hours, p_dg, 'r-', linewidth=2, marker='o')
    axes[1, 0].set_xlabel('小时')
    axes[1, 0].set_ylabel('柴油机功率 (MW)')
    axes[1, 0].set_title('PPO调度 - 柴油机功率')
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(hours, soc, 'g-', linewidth=2, marker='o')
    axes[1, 1].axhline(y=0.2, color='r', linestyle='--', alpha=0.5)
    axes[1, 1].axhline(y=0.8, color='r', linestyle='--', alpha=0.5)
    axes[1, 1].set_xlabel('小时')
    axes[1, 1].set_ylabel('SOC')
    axes[1, 1].set_title('PPO调度 - 电池SOC')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('./demo_integrated_system.png', dpi=150, bbox_inches='tight')
    print(f"\n综合分析图已保存: ./demo_integrated_system.png")
    plt.close()
    
    print(f"\n{'='*70}")
    print("演示完成!")
    print(f"{'='*70}\n")


def main():
    """主函数"""
    print(f"\n{'='*70}")
    print("微电网集成调度系统演示")
    print("LSTM气候预测 + PPO强化学习调度")
    print(f"{'='*70}")
    
    try:
        demo_integrated_workflow()
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
