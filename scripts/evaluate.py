"""
微电网强化学习模型评估脚本

用法:
    python scripts/evaluate.py --model-path ppo_microgrid_final --n-episodes 10
    python scripts/evaluate.py --model-path ppo_microgrid_final --data-path data/datasets/Xibei_Typical_Data.xlsx
"""

import argparse
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environments.microgrid_env import MicroGridEnv
from data.data_generator import MicroGridDataGenerator


def evaluate_model(
    model_path: str,
    data_path: str = "data/datasets/Xibei_Typical_Data.xlsx",
    n_episodes: int = 10,
    deterministic: bool = True,
    sell_price: float = 0.372,
    verbose: bool = True,
    add_prediction_error: bool = False,  # 新增：是否添加预测误差
    prediction_error_std: float = 0.05     # 新增：预测误差标准差
):
    """
    评估训练好的模型
    
    参数:
        model_path: 模型路径
        data_path: 测试数据路径
        n_episodes: 评估episode数量
        deterministic: 是否使用确定性策略
        sell_price: 售电价格
        verbose: 是否打印详细信息
        add_prediction_error: 是否添加预测误差（增加随机性）
        prediction_error_std: 预测误差标准差
        
    返回:
        评估结果字典
    """
    # 加载数据生成器
    if add_prediction_error:
        # 添加噪声配置以增加随机性
        noise_config = {
            'noise_level': prediction_error_std,
            'scale_range': [0.95, 1.05],
            'shift_range': [-1, 1]
        }
    else:
        noise_config = None
    
    test_gen = MicroGridDataGenerator(file_path=data_path, noise_config=noise_config)
    
    # 创建环境
    test_env = MicroGridEnv(data_generator=test_gen, sell_price=sell_price)
    test_env = Monitor(test_env)
    
    # 加载模型
    model = PPO.load(model_path, env=test_env)
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"开始评估模型: {model_path}")
        print(f"测试数据: {data_path}")
        print(f"评估episode数: {n_episodes}")
        print(f"确定性策略: {deterministic}")
        print(f"{'='*60}\n")
    
    # 收集评估指标
    episode_rewards = []
    episode_lengths = []
    episode_costs = []
    episode_eco_costs = []
    episode_env_costs = []
    
    # 详细记录每个episode的数据（用于后续可视化）
    detailed_data = []
    
    for episode in range(n_episodes):
        obs, info = test_env.reset()
        done = False
        truncated = False
        
        episode_reward = 0
        episode_length = 0
        episode_eco_cost = 0
        episode_env_cost = 0
        
        # 记录每个step的数据
        step_data = {
            'episode': episode,
            'time': [],
            'wt': [],
            'pv': [],
            'load': [],
            'soc': [],
            'p_dg': [],
            'p_ch': [],
            'p_dis': [],
            'p_grid_in': [],
            'p_grid_out': [],
            'p_curt': [],
            'eco_cost': [],
            'env_cost': [],
            'total_cost': [],
            'reward': []
        }
        
        while not done and not truncated:
            action, _states = model.predict(obs, deterministic=deterministic)
            obs, reward, done, truncated, info = test_env.step(action)
            
            episode_reward += reward
            episode_length += 1
            
            # 记录详细数据
            if 'eco_cost' in info:
                episode_eco_cost += info['eco_cost']
            if 'env_cost' in info:
                episode_env_cost += info['env_cost']
            
            # 保存每个step的详细数据
            step_data['time'].append(info.get('t', len(step_data['time'])))
            step_data['wt'].append(info.get('WT', 0))
            step_data['pv'].append(info.get('PV', 0))
            step_data['load'].append(info.get('Load', 0))
            step_data['soc'].append(info.get('SOC', 0))
            step_data['p_dg'].append(info.get('P_DG', 0))
            step_data['p_ch'].append(info.get('P_ch', 0))
            step_data['p_dis'].append(info.get('P_dis', 0))
            step_data['p_grid_in'].append(info.get('P_Grid_in', 0))
            step_data['p_grid_out'].append(info.get('P_Grid_out', 0))
            step_data['p_curt'].append(info.get('P_curt', 0))
            step_data['eco_cost'].append(info.get('eco_cost', 0))
            step_data['env_cost'].append(info.get('env_cost', 0))
            step_data['total_cost'].append(info.get('total_cost', 0))
            step_data['reward'].append(reward)
        
        episode_total_cost = episode_eco_cost + episode_env_cost
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        episode_costs.append(episode_total_cost)
        episode_eco_costs.append(episode_eco_cost)
        episode_env_costs.append(episode_env_cost)
        
        detailed_data.append(step_data)
        
        if verbose:
            print(f"Episode {episode+1}/{n_episodes}: "
                  f"Reward={episode_reward:.2f}, "
                  f"Length={episode_length}, "
                  f"Total Cost={episode_total_cost:.2f}元, "
                  f"Eco Cost={episode_eco_cost:.2f}元, "
                  f"Env Cost={episode_env_cost:.2f}元")
    
    # 计算统计指标
    results = {
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'mean_length': np.mean(episode_lengths),
        'mean_total_cost': np.mean(episode_costs),
        'std_total_cost': np.std(episode_costs),
        'mean_eco_cost': np.mean(episode_eco_costs),
        'mean_env_cost': np.mean(episode_env_costs),
        'episode_rewards': episode_rewards,
        'episode_costs': episode_costs,
        'detailed_data': detailed_data
    }
    
    if verbose:
        print(f"\n{'='*60}")
        print("评估结果汇总:")
        print(f"{'='*60}")
        print(f"平均奖励: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
        print(f"平均回合长度: {results['mean_length']:.1f}")
        print(f"平均总成本: {results['mean_total_cost']:.2f} ± {results['std_total_cost']:.2f} 元")
        print(f"平均经济成本: {results['mean_eco_cost']:.2f} 元")
        print(f"平均环境成本: {results['mean_env_cost']:.2f} 元")
        print(f"{'='*60}\n")
    
    test_env.close()
    
    return results


def convert_to_native(obj):
    """将numpy类型转换为Python原生类型"""
    if hasattr(obj, 'item'):  # numpy scalar
        return obj.item()
    elif isinstance(obj, (list, tuple)):
        return [convert_to_native(x) for x in obj]
    elif isinstance(obj, dict):
        return {k: convert_to_native(v) for k, v in obj.items()}
    return obj


def save_evaluation_results(results: dict, save_path: str):
    """保存评估结果到文件"""
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
    
    # 保存汇总统计（转换为原生Python类型）
    summary = {
        'mean_reward': float(results['mean_reward']),
        'std_reward': float(results['std_reward']),
        'mean_length': float(results['mean_length']),
        'mean_total_cost': float(results['mean_total_cost']),
        'std_total_cost': float(results['std_total_cost']),
        'mean_eco_cost': float(results['mean_eco_cost']),
        'mean_env_cost': float(results['mean_env_cost']),
        'episode_rewards': [float(r) for r in results['episode_rewards']],
        'episode_costs': [float(c) for c in results['episode_costs']]
    }
    
    # 保存为JSON
    import json
    with open(save_path.replace('.csv', '_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    
    # 保存详细数据为CSV
    all_data = []
    for ep_data in results['detailed_data']:
        episode = ep_data['episode']
        for i in range(len(ep_data['time'])):
            row = {'episode': episode}
            for key in ep_data:
                if key != 'episode' and i < len(ep_data[key]):
                    row[key] = ep_data[key][i]
            all_data.append(row)
    
    df = pd.DataFrame(all_data)
    df.to_csv(save_path.replace('.json', '_detailed.csv'), index=False)
    
    print(f"评估结果已保存到: {save_path}")


def main():
    parser = argparse.ArgumentParser(description='评估微电网强化学习模型')
    parser.add_argument('--model-path', type=str, default='ppo_microgrid_final',
                        help='模型路径')
    parser.add_argument('--data-path', type=str, default='data/datasets/Xibei_Typical_Data.xlsx',
                        help='测试数据路径')
    parser.add_argument('--n-episodes', type=int, default=10,
                        help='评估episode数量')
    parser.add_argument('--deterministic', action='store_true', default=True,
                        help='使用确定性策略')
    parser.add_argument('--stochastic', action='store_true',
                        help='使用随机策略（覆盖deterministic）')
    parser.add_argument('--sell-price', type=float, default=0.372,
                        help='售电价格')
    parser.add_argument('--save-path', type=str, default=None,
                        help='保存评估结果的路径')
    parser.add_argument('--quiet', action='store_true',
                        help='静默模式，不打印详细信息')
    parser.add_argument('--add-prediction-error', action='store_true',
                        help='添加预测误差（增加随机性）')
    parser.add_argument('--prediction-error-std', type=float, default=0.05,
                        help='预测误差标准差（默认0.05）')
    
    args = parser.parse_args()
    
    # 处理stochastic参数
    deterministic = not args.stochastic if args.stochastic else args.deterministic
    
    # 运行评估
    results = evaluate_model(
        model_path=args.model_path,
        data_path=args.data_path,
        n_episodes=args.n_episodes,
        deterministic=deterministic,
        sell_price=args.sell_price,
        verbose=not args.quiet,
        add_prediction_error=args.add_prediction_error,
        prediction_error_std=args.prediction_error_std
    )
    
    # 保存结果
    if args.save_path:
        save_evaluation_results(results, args.save_path)
    
    return results


if __name__ == '__main__':
    main()
