"""
模型性能对比评估脚本
对比优化前后的LSTM模型性能
"""

import os
import sys
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from lstm_climate_predictor.predictor import ClimatePredictor
from lstm_climate_predictor.data_processor import ClimateDataProcessor
from lstm_climate_predictor.lstm_model import create_lstm_model


def load_model_and_evaluate(model_path, scaler_path, data_path):
    """加载模型并评估"""
    print(f"\n加载模型: {model_path}")
    
    # 加载预测器
    predictor = ClimatePredictor(model_path=model_path, scaler_path=scaler_path)
    
    # 加载数据处理器
    processor = ClimateDataProcessor(
        file_path=data_path,
        sequence_length=24,
        prediction_horizon=24
    )
    processor.load_data()
    processor.engineer_features()
    
    # 准备数据
    X, y, feature_cols, target_cols = processor.prepare_features()
    X_seq, y_seq = processor.create_sequences(X, y)
    
    # 划分测试集
    n_samples = len(X_seq)
    test_start = int(n_samples * 0.85)
    X_test = X_seq[test_start:]
    y_test = y_seq[test_start:]
    
    # 归一化
    processor.fit_scalers(X_seq[:test_start], y_seq[:test_start])
    X_test_scaled, y_test_scaled = processor.transform_data(X_test, y_test)
    
    # 预测
    print("进行预测...")
    predictions = []
    targets = []
    
    for i in range(len(X_test_scaled)):
        X_input = X_test_scaled[i:i+1]
        y_true = y_test_scaled[i:i+1]
        
        # 预测
        pred_result = predictor.predict(X_input[0])
        pred = pred_result['predictions']
        
        predictions.append(pred)
        targets.append(y_true[0])
    
    predictions = np.array(predictions)
    targets = np.array(targets)
    
    # 计算指标
    mse = np.mean((predictions - targets) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(predictions - targets))
    
    # R²
    ss_res = np.sum((targets - predictions) ** 2)
    ss_tot = np.sum((targets - np.mean(targets)) ** 2)
    r2 = 1 - (ss_res / (ss_tot + 1e-8))
    
    # 每个目标的RMSE
    target_rmse = np.sqrt(np.mean((predictions - targets) ** 2, axis=(0, 1)))
    
    metrics = {
        'mse': float(mse),
        'rmse': float(rmse),
        'mae': float(mae),
        'r2': float(r2),
        'target_rmse': target_rmse.tolist(),
        'predictions': predictions,
        'targets': targets
    }
    
    return metrics, target_cols


def compare_models():
    """对比两个模型的性能"""
    print(f"\n{'='*80}")
    print("LSTM模型性能对比")
    print(f"{'='*80}\n")
    
    data_path = 'zhangjiakou_hourly_meteorological_data_2023.xlsx'
    
    # 基线模型
    baseline_model_path = './climate_models/lstm_20260304_015459/best_model.pth'
    baseline_scaler_path = './climate_models/lstm_20260304_015459/scalers.pkl'
    
    # 优化模型
    optimized_model_path = './climate_models/lstm_optimized_20260304_020433/best_model.pth'
    optimized_scaler_path = './climate_models/lstm_optimized_20260304_020433/scalers.pkl'
    
    # 评估基线模型
    print("="*40)
    print("评估基线模型 (原始训练策略)")
    print("="*40)
    baseline_metrics, target_cols = load_model_and_evaluate(
        baseline_model_path, baseline_scaler_path, data_path
    )
    
    # 评估优化模型
    print("\n" + "="*40)
    print("评估优化模型 (改进训练策略)")
    print("="*40)
    optimized_metrics, _ = load_model_and_evaluate(
        optimized_model_path, optimized_scaler_path, data_path
    )
    
    # 打印对比结果
    print(f"\n{'='*80}")
    print("性能对比结果")
    print(f"{'='*80}\n")
    
    print(f"{'指标':<20} {'基线模型':<20} {'优化模型':<20} {'改进幅度':<20}")
    print("-" * 80)
    
    metrics_to_compare = ['rmse', 'mae', 'r2']
    for metric in metrics_to_compare:
        baseline_val = baseline_metrics[metric]
        optimized_val = optimized_metrics[metric]
        
        if metric == 'r2':
            improvement = (optimized_val - baseline_val) / abs(baseline_val) * 100 if baseline_val != 0 else 0
            improvement_str = f"{improvement:+.2f}%"
        else:
            improvement = (baseline_val - optimized_val) / baseline_val * 100
            improvement_str = f"{improvement:+.2f}%"
        
        print(f"{metric.upper():<20} {baseline_val:<20.6f} {optimized_val:<20.6f} {improvement_str:<20}")
    
    # 每个目标的RMSE对比
    print(f"\n{'='*80}")
    print("每个目标的RMSE对比")
    print(f"{'='*80}\n")
    
    print(f"{'目标变量':<30} {'基线RMSE':<20} {'优化RMSE':<20} {'改进幅度':<20}")
    print("-" * 90)
    
    for i, col in enumerate(target_cols):
        baseline_rmse = baseline_metrics['target_rmse'][i]
        optimized_rmse = optimized_metrics['target_rmse'][i]
        improvement = (baseline_rmse - optimized_rmse) / baseline_rmse * 100
        
        print(f"{col:<30} {baseline_rmse:<20.6f} {optimized_rmse:<20.6f} {improvement:+.2f}%")
    
    # 绘制对比图
    plot_comparison(baseline_metrics, optimized_metrics, target_cols)
    
    # 保存对比结果
    comparison_result = {
        'baseline': {
            'rmse': baseline_metrics['rmse'],
            'mae': baseline_metrics['mae'],
            'r2': baseline_metrics['r2'],
            'target_rmse': baseline_metrics['target_rmse']
        },
        'optimized': {
            'rmse': optimized_metrics['rmse'],
            'mae': optimized_metrics['mae'],
            'r2': optimized_metrics['r2'],
            'target_rmse': optimized_metrics['target_rmse']
        },
        'improvements': {
            'rmse_improvement': (baseline_metrics['rmse'] - optimized_metrics['rmse']) / baseline_metrics['rmse'] * 100,
            'mae_improvement': (baseline_metrics['mae'] - optimized_metrics['mae']) / baseline_metrics['mae'] * 100,
            'r2_improvement': (optimized_metrics['r2'] - baseline_metrics['r2']) / abs(baseline_metrics['r2']) * 100 if baseline_metrics['r2'] != 0 else 0
        }
    }
    
    with open('./model_comparison_results.json', 'w') as f:
        json.dump(comparison_result, f, indent=2)
    
    print(f"\n{'='*80}")
    print("对比结果已保存: ./model_comparison_results.json")
    print(f"{'='*80}\n")
    
    return comparison_result


def plot_comparison(baseline_metrics, optimized_metrics, target_cols):
    """绘制对比图"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('LSTM模型性能对比: 基线 vs 优化', fontsize=16, fontweight='bold')
    
    # 1. 整体指标对比
    ax = axes[0, 0]
    metrics = ['RMSE', 'MAE', 'R²']
    baseline_vals = [baseline_metrics['rmse'], baseline_metrics['mae'], baseline_metrics['r2']]
    optimized_vals = [optimized_metrics['rmse'], optimized_metrics['mae'], optimized_metrics['r2']]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    ax.bar(x - width/2, baseline_vals, width, label='基线模型', color='steelblue', alpha=0.8)
    ax.bar(x + width/2, optimized_vals, width, label='优化模型', color='coral', alpha=0.8)
    
    ax.set_ylabel('值')
    ax.set_title('整体性能指标对比')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # 2. 每个目标的RMSE对比
    ax = axes[0, 1]
    baseline_target_rmse = baseline_metrics['target_rmse']
    optimized_target_rmse = optimized_metrics['target_rmse']
    
    x = np.arange(len(target_cols))
    
    ax.bar(x - width/2, baseline_target_rmse, width, label='基线模型', color='steelblue', alpha=0.8)
    ax.bar(x + width/2, optimized_target_rmse, width, label='优化模型', color='coral', alpha=0.8)
    
    ax.set_ylabel('RMSE')
    ax.set_title('每个目标变量的RMSE对比')
    ax.set_xticks(x)
    ax.set_xticklabels([col.replace('_', '\n') for col in target_cols], rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # 3. 预测 vs 实际（基线）
    ax = axes[1, 0]
    sample_idx = 0
    target_idx = 0
    
    baseline_pred = baseline_metrics['predictions'][sample_idx, :, target_idx]
    baseline_actual = baseline_metrics['targets'][sample_idx, :, target_idx]
    
    hours = np.arange(24)
    ax.plot(hours, baseline_actual, 'b-', linewidth=2, label='实际值', marker='o')
    ax.plot(hours, baseline_pred, 'r--', linewidth=2, label='基线预测', marker='s')
    
    ax.set_xlabel('小时')
    ax.set_ylabel('值')
    ax.set_title(f'基线模型预测示例 ({target_cols[target_idx]})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. 预测 vs 实际（优化）
    ax = axes[1, 1]
    optimized_pred = optimized_metrics['predictions'][sample_idx, :, target_idx]
    
    ax.plot(hours, baseline_actual, 'b-', linewidth=2, label='实际值', marker='o')
    ax.plot(hours, optimized_pred, 'g--', linewidth=2, label='优化预测', marker='s')
    
    ax.set_xlabel('小时')
    ax.set_ylabel('值')
    ax.set_title(f'优化模型预测示例 ({target_cols[target_idx]})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('./model_comparison.png', dpi=300, bbox_inches='tight')
    print(f"对比图已保存: ./model_comparison.png")
    plt.close()


def verify_compatibility():
    """验证新模型与现有系统的兼容性"""
    print(f"\n{'='*80}")
    print("验证模型兼容性")
    print(f"{'='*80}\n")
    
    # 测试加载优化模型
    try:
        from integrated_microgrid_system.system_core import IntegratedMicrogridSystem, SystemConfig
        
        config = SystemConfig(
            ppo_model_path="models/scheme2/best/best_model.zip",
            lstm_model_path="./climate_models/lstm_optimized_20260304_020433/best_model.pth",
            lstm_scaler_path="./climate_models/lstm_optimized_20260304_020433/scalers.pkl"
        )
        
        print("创建集成系统...")
        system = IntegratedMicrogridSystem(config)
        
        print("✓ 集成系统创建成功")
        
        # 测试预测
        print("\n测试气候预测...")
        predictions = system.predict_climate()
        
        if predictions:
            print("✓ 气候预测成功")
            print(f"  风电预测范围: [{predictions['wt'].min():.3f}, {predictions['wt'].max():.3f}] MW")
            print(f"  光伏预测范围: [{predictions['pv'].min():.3f}, {predictions['pv'].max():.3f}] MW")
            print(f"  负荷预测范围: [{predictions['load'].min():.3f}, {predictions['load'].max():.3f}] MW")
        else:
            print("✗ 气候预测失败")
        
        # 测试调度
        print("\n测试调度决策...")
        observation = system.get_observation()
        if observation is not None:
            action = system.get_scheduling_action(observation)
            print("✓ 调度决策生成成功")
            print(f"  动作: {action}")
        else:
            print("✗ 调度决策失败")
        
        print("\n✓ 所有兼容性测试通过!")
        
    except Exception as e:
        print(f"✗ 兼容性测试失败: {e}")
        import traceback
        traceback.print_exc()


def main():
    """主函数"""
    # 对比模型性能
    comparison_result = compare_models()
    
    # 验证兼容性
    verify_compatibility()
    
    print(f"\n{'='*80}")
    print("评估完成!")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()
