"""
PPO模型训练脚本 - 对齐PDF建模的环境
使用stable-baselines3训练PPO模型
"""

import os
import sys
import yaml
import argparse
from datetime import datetime

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    EvalCallback,
    CheckpointCallback,
    CallbackList
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import torch
import torch.nn as nn

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from environments.microgrid_env_aligned import MicroGridEnvAligned
from data.data_generator import MicroGridDataGenerator


class MicroGridFeatureExtractor(BaseFeaturesExtractor):
    """
    自定义特征提取器 - 处理78维观测向量
    """
    def __init__(self, observation_space: spaces.Box, features_dim: int = 128):
        super().__init__(observation_space, features_dim)
        n_input = observation_space.shape[0]  # 78
        
        self.network = nn.Sequential(
            nn.Linear(n_input, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, features_dim),
            nn.ReLU()
        )
    
    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.network(observations)


def make_env(data_path='张家口算例(1).xlsx', **env_kwargs):
    """
    创建环境的工厂函数
    """
    def _init():
        # 读取张家口算例数据
        import pandas as pd
        
        df = pd.read_excel(data_path, header=1)  # 第二行是列名
        
        # 数据已经是MW单位，直接使用
        wt = df['WT_MW'].values  # 风电出力 MW
        pv = df['PV_MW'].values  # 光伏出力 MW
        load = df['Load_MW'].values  # 负荷 MW
        
        # 获取购电价格
        buy_price = df['Buy_Price (元/kWh)'].values
        
        # 创建数据生成器
        from data.data_generator import MicroGridDataGenerator
        
        # 临时保存处理后的数据
        processed_df = pd.DataFrame({
            'WT': wt,
            'PV': pv,
            'Load': load,
            'Buy_Price': buy_price
        })
        temp_path = 'temp_processed_data.xlsx'
        processed_df.to_excel(temp_path, index=False)
        
        data_generator = MicroGridDataGenerator(temp_path)
        
        # 创建环境
        env = MicroGridEnvAligned(
            data_generator=data_generator,
            **env_kwargs
        )
        
        # 包装Monitor用于记录训练数据
        env = Monitor(env)
        return env
    return _init


def train_ppo(config_path='configs/ppo_config_aligned.yaml'):
    """
    训练PPO模型
    """
    # 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    print("=" * 60)
    print("PPO模型训练 - 对齐PDF建模")
    print("=" * 60)
    print(f"配置文件: {config_path}")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("-" * 60)
    
    # 创建保存目录
    save_dir = config['training']['save_dir']
    log_dir = config['training']['log_dir']
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    # 创建时间戳目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_dir = os.path.join(save_dir, f'ppo_aligned_{timestamp}')
    os.makedirs(model_dir, exist_ok=True)
    
    # 保存配置
    with open(os.path.join(model_dir, 'config.yaml'), 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
    
    # 创建环境
    print("\n[1/4] 创建环境...")
    env_kwargs = {
        'wt_max': config['env']['wt_max'],
        'pv_max': config['env']['pv_max'],
        'load_max': config['env']['load_max'],
        'sell_price': config['env']['sell_price'],
        'w1': config['env']['w1'],
        'w2': config['env']['w2'],
        'reward_scale': config['env']['reward_scale']
    }
    
    # 创建训练环境
    train_env = DummyVecEnv([make_env(**env_kwargs)])
    
    # 创建评估环境
    eval_env = DummyVecEnv([make_env(**env_kwargs)])
    
    print(f"  ✓ 训练环境创建完成")
    print(f"  ✓ 评估环境创建完成")
    
    # 定义策略网络架构
    print("\n[2/4] 配置PPO模型...")
    policy_kwargs = {
        'net_arch': config['policy']['net_arch'],
        'activation_fn': nn.ReLU,
        'features_extractor_class': MicroGridFeatureExtractor,
        'features_extractor_kwargs': {'features_dim': 128}
    }
    
    # 创建PPO模型
    ppo_config = config['ppo']
    model = PPO(
        'MlpPolicy',  # 使用MlpPolicy支持MultiDiscrete动作空间
        train_env,
        learning_rate=ppo_config['learning_rate'],
        n_steps=ppo_config['n_steps'],
        batch_size=ppo_config['batch_size'],
        n_epochs=ppo_config['n_epochs'],
        gamma=ppo_config['gamma'],
        gae_lambda=ppo_config['gae_lambda'],
        clip_range=ppo_config['clip_range'],
        clip_range_vf=ppo_config['clip_range_vf'],
        ent_coef=ppo_config['ent_coef'],
        vf_coef=ppo_config['vf_coef'],
        max_grad_norm=ppo_config['max_grad_norm'],
        use_sde=ppo_config['use_sde'],
        sde_sample_freq=ppo_config['sde_sample_freq'],
        policy_kwargs=policy_kwargs,
        verbose=1,
        tensorboard_log=log_dir,
        device='auto'
    )
    
    print(f"  ✓ PPO模型创建完成")
    print(f"  - 学习率: {ppo_config['learning_rate']}")
    print(f"  - 网络架构: {config['policy']['net_arch']}")
    print(f"  - 批量大小: {ppo_config['batch_size']}")
    
    # 设置回调
    print("\n[3/4] 设置训练回调...")
    
    # 评估回调
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=model_dir,
        log_path=log_dir,
        eval_freq=config['evaluation']['eval_freq'],
        deterministic=config['evaluation']['deterministic'],
        n_eval_episodes=config['evaluation']['n_eval_episodes'],
        verbose=1
    )
    
    # 检查点回调
    checkpoint_callback = CheckpointCallback(
        save_freq=config['training']['save_freq'],
        save_path=model_dir,
        name_prefix="ppo_aligned_model",
        verbose=1
    )
    
    # 组合回调
    callbacks = CallbackList([eval_callback, checkpoint_callback])
    
    print(f"  ✓ 评估回调设置完成 (每{config['evaluation']['eval_freq']}步评估)")
    print(f"  ✓ 检查点回调设置完成 (每{config['training']['save_freq']}步保存)")
    
    # 开始训练
    print("\n[4/4] 开始训练...")
    print(f"  总训练步数: {config['training']['total_timesteps']}")
    print(f"  模型保存目录: {model_dir}")
    print(f"  日志目录: {log_dir}")
    print("-" * 60)
    
    try:
        model.learn(
            total_timesteps=config['training']['total_timesteps'],
            callback=callbacks,
            progress_bar=True
        )
        
        # 保存最终模型
        final_model_path = os.path.join(model_dir, 'final_model')
        model.save(final_model_path)
        print(f"\n✓ 训练完成！")
        print(f"  最终模型保存至: {final_model_path}")
        print(f"  最佳模型保存至: {os.path.join(model_dir, 'best_model')}")
        
    except KeyboardInterrupt:
        print("\n⚠ 训练被用户中断")
        # 保存中断时的模型
        interrupt_path = os.path.join(model_dir, 'interrupted_model')
        model.save(interrupt_path)
        print(f"  中断模型保存至: {interrupt_path}")
    
    print("=" * 60)
    print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    return model, model_dir


def evaluate_model(model_path, n_episodes=10):
    """
    评估训练好的模型
    """
    print("\n" + "=" * 60)
    print("模型评估")
    print("=" * 60)
    
    # 加载模型
    model = PPO.load(model_path)
    print(f"✓ 模型加载完成: {model_path}")
    
    # 创建环境
    env = make_env()()
    
    # 评估
    episode_rewards = []
    episode_costs = []
    
    for episode in range(n_episodes):
        obs, _ = env.reset()
        done = False
        episode_reward = 0
        episode_cost = 0
        step = 0
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward
            if 'total_cost' in info:
                episode_cost += info['total_cost']
            step += 1
        
        episode_rewards.append(episode_reward)
        episode_costs.append(episode_cost)
        print(f"  Episode {episode+1}: Reward={episode_reward:.2f}, Cost={episode_cost:.2f}, Steps={step}")
    
    print("-" * 60)
    print(f"平均奖励: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"平均成本: {np.mean(episode_costs):.2f} ± {np.std(episode_costs):.2f}")
    print("=" * 60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PPO模型训练 - 对齐PDF建模')
    parser.add_argument('--config', type=str, default='configs/ppo_config_aligned.yaml',
                        help='配置文件路径')
    parser.add_argument('--evaluate', type=str, default=None,
                        help='评估模型路径')
    parser.add_argument('--n_episodes', type=int, default=10,
                        help='评估episode数量')
    
    args = parser.parse_args()
    
    if args.evaluate:
        # 评估模式
        evaluate_model(args.evaluate, args.n_episodes)
    else:
        # 训练模式
        train_ppo(args.config)
