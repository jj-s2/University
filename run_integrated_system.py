"""
集成微电网系统运行脚本
端到端运行LSTM气候预测 + PPO调度决策
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from integrated_microgrid_system.system_core import (
    IntegratedMicrogridSystem, 
    SystemConfig,
    create_integrated_system
)
from integrated_microgrid_system.visualizer import SystemVisualizer


def run_integration_demo(
    ppo_model_path: str = "models/scheme2/best/best_model.zip",
    lstm_model_path: str = None,
    weather_data_path: str = "zhangjiakou_hourly_meteorological_data_2023.xlsx",
    n_hours: int = 24,
    visualize: bool = True
):
    """
    运行集成系统演示
    
    Args:
        ppo_model_path: PPO模型路径
        lstm_model_path: LSTM模型路径
        weather_data_path: 气象数据路径
        n_hours: 运行小时数
        visualize: 是否生成可视化
    """
    print(f"\n{'='*80}")
    print("微电网集成调度系统 - 端到端演示")
    print(f"{'='*80}\n")
    
    # 1. 创建集成系统
    print("步骤 1: 初始化集成系统")
    config = SystemConfig(
        ppo_model_path=ppo_model_path,
        lstm_model_path=lstm_model_path,
        weather_data_path=weather_data_path
    )
    
    system = IntegratedMicrogridSystem(config)
    
    # 2. 进行气候预测
    print("\n步骤 2: 进行气候预测")
    predictions = system.predict_climate()
    
    if predictions:
        print("气候预测结果:")
        print(f"  风电预测范围: [{predictions['wt'].min():.3f}, {predictions['wt'].max():.3f}] MW")
        print(f"  光伏预测范围: [{predictions['pv'].min():.3f}, {predictions['pv'].max():.3f}] MW")
        print(f"  负荷预测范围: [{predictions['load'].min():.3f}, {predictions['load'].max():.3f}] MW")
    else:
        print("  ! 使用默认数据生成器")
    
    # 3. 运行仿真
    print(f"\n步骤 3: 运行 {n_hours} 小时仿真")
    
    # 准备外部气象数据（用于逐步更新）
    external_weather = None
    if os.path.exists(weather_data_path):
        weather_df = pd.read_excel(weather_data_path)
        external_weather = weather_df.head(n_hours)
    
    history = system.run_simulation(n_hours=n_hours, external_weather_data=external_weather)
    
    # 4. 生成可视化
    if visualize and predictions:
        print("\n步骤 4: 生成可视化报告")
        visualizer = SystemVisualizer(output_dir='./integration_visualizations')
        
        report_dir = visualizer.generate_report(
            predictions=predictions,
            history=history,
            save_dir='./integration_results'
        )
        
        print(f"可视化报告已生成: {report_dir}")
    
    # 5. 保存运行历史
    print("\n步骤 5: 保存运行历史")
    system.save_operation_history('./integration_results/operation_history.json')
    
    # 6. 打印统计信息
    print(f"\n{'='*80}")
    print("运行统计")
    print(f"{'='*80}")
    
    avg_dg = np.mean([h['p_dg'] for h in history])
    avg_soc = np.mean([h['soc'] for h in history])
    min_soc = min([h['soc'] for h in history])
    max_soc = max([h['soc'] for h in history])
    
    print(f"平均柴油机功率: {avg_dg:.3f} MW")
    print(f"平均SOC: {avg_soc:.3f}")
    print(f"SOC范围: [{min_soc:.3f}, {max_soc:.3f}]")
    
    if predictions:
        total_renewable = np.sum(predictions['wt'] + predictions['pv'])
        total_load = np.sum(predictions['load'])
        renewable_ratio = total_renewable / total_load * 100
        print(f"可再生能源占比: {renewable_ratio:.1f}%")
    
    print(f"{'='*80}\n")
    
    return system, history, predictions


def run_with_lstm_prediction_only(
    lstm_model_path: str,
    weather_data_path: str = "zhangjiakou_hourly_meteorological_data_2023.xlsx"
):
    """
    仅运行LSTM气候预测（不加载PPO模型）
    
    Args:
        lstm_model_path: LSTM模型路径
        weather_data_path: 气象数据路径
    """
    print(f"\n{'='*80}")
    print("LSTM气候预测演示")
    print(f"{'='*80}\n")
    
    from lstm_climate_predictor.predictor import ClimatePredictor
    
    # 加载预测器
    predictor = ClimatePredictor(model_path=lstm_model_path)
    
    # 加载气象数据
    weather_df = pd.read_excel(weather_data_path)
    
    # 进行预测
    print("进行气候预测...")
    pred_df = predictor.predict_from_dataframe(weather_df)
    
    # 转换为PPO格式
    predictions = predictor.convert_to_ppo_format(
        pred_df[predictor.target_columns].values
    )
    
    print("\n预测结果:")
    print(f"  风电: 均值={predictions['wt'].mean():.3f}, 最大={predictions['wt'].max():.3f}")
    print(f"  光伏: 均值={predictions['pv'].mean():.3f}, 最大={predictions['pv'].max():.3f}")
    print(f"  负荷: 均值={predictions['load'].mean():.3f}, 最大={predictions['load'].max():.3f}")
    
    # 可视化
    visualizer = SystemVisualizer(output_dir='./climate_visualizations')
    visualizer.plot_climate_predictions(predictions)
    
    print(f"\n可视化结果已保存到: ./climate_visualizations")
    
    return predictor, predictions


def train_and_run(
    weather_data_path: str = "zhangjiakou_hourly_meteorological_data_2023.xlsx",
    epochs: int = 50,
    n_hours: int = 24
):
    """
    训练LSTM模型并运行集成系统
    
    Args:
        weather_data_path: 气象数据路径
        epochs: 训练轮数
        n_hours: 仿真小时数
    """
    print(f"\n{'='*80}")
    print("训练LSTM模型并运行集成系统")
    print(f"{'='*80}\n")
    
    # 1. 训练LSTM模型
    print("步骤 1: 训练LSTM气候预测模型")
    from train_lstm_climate import train_lstm_model
    
    trainer, processor, config = train_lstm_model(
        data_path=weather_data_path,
        sequence_length=24,
        prediction_horizon=24,
        hidden_dim=128,
        num_layers=2,
        batch_size=32,
        learning_rate=1e-3,
        epochs=epochs
    )
    
    # 2. 运行集成系统
    print("\n步骤 2: 运行集成系统")
    lstm_model_path = os.path.join(trainer.model_dir, 'best_model.pth')
    
    system, history, predictions = run_integration_demo(
        ppo_model_path="models/scheme2/best/best_model.zip",
        lstm_model_path=lstm_model_path,
        weather_data_path=weather_data_path,
        n_hours=n_hours,
        visualize=True
    )
    
    return trainer, system, history, predictions


def main():
    parser = argparse.ArgumentParser(
        description='运行集成微电网系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 运行完整集成系统（使用已有模型）
  python run_integrated_system.py --mode run
  
  # 训练LSTM并运行
  python run_integrated_system.py --mode train --epochs 50
  
  # 仅运行LSTM预测
  python run_integrated_system.py --mode predict --lstm-model path/to/model.pth
  
  # 运行24小时仿真
  python run_integrated_system.py --mode run --hours 24
        """
    )
    
    parser.add_argument('--mode', type=str, default='run',
                       choices=['run', 'train', 'predict', 'train-and-run'],
                       help='运行模式')
    parser.add_argument('--ppo-model', type=str, 
                       default='models/scheme2/best/best_model.zip',
                       help='PPO模型路径')
    parser.add_argument('--lstm-model', type=str, default=None,
                       help='LSTM模型路径')
    parser.add_argument('--weather-data', type=str,
                       default='zhangjiakou_hourly_meteorological_data_2023.xlsx',
                       help='气象数据路径')
    parser.add_argument('--hours', type=int, default=24,
                       help='仿真小时数')
    parser.add_argument('--epochs', type=int, default=50,
                       help='LSTM训练轮数')
    parser.add_argument('--no-viz', action='store_true',
                       help='禁用可视化')
    
    args = parser.parse_args()
    
    if args.mode == 'run':
        run_integration_demo(
            ppo_model_path=args.ppo_model,
            lstm_model_path=args.lstm_model,
            weather_data_path=args.weather_data,
            n_hours=args.hours,
            visualize=not args.no_viz
        )
    
    elif args.mode == 'train':
        from train_lstm_climate import train_lstm_model
        train_lstm_model(
            data_path=args.weather_data,
            epochs=args.epochs
        )
    
    elif args.mode == 'predict':
        if args.lstm_model is None:
            print("错误: 预测模式需要指定 --lstm-model")
            return
        run_with_lstm_prediction_only(
            lstm_model_path=args.lstm_model,
            weather_data_path=args.weather_data
        )
    
    elif args.mode == 'train-and-run':
        train_and_run(
            weather_data_path=args.weather_data,
            epochs=args.epochs,
            n_hours=args.hours
        )


if __name__ == '__main__':
    main()
