"""
微电网强化学习训练脚本（增强版）

支持配置文件加载、完善的日志记录和评估

用法:
    python scripts/run.py
    python scripts/run.py --config configs/ppo_config.yaml
    python scripts/run.py --use-wandb --run-name experiment_001
"""

import argparse
import os
import sys
import numpy as np

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from environments.microgrid_env import MicroGridEnv
from data.data_generator import MicroGridDataGenerator
from models.networks.cnn import CustomCNN
from utils.config import load_config, Config
from utils.logger import Logger


def create_envs(config: Config):
    """
    创建训练和测试环境
    
    参数:
        config: 配置对象
        
    返回:
        train_env, test_env
    """
    # 数据配置
    data_config = config.get("data", {})
    train_path = data_config.get("train_path", "data/datasets/ZhangJiakou_Data.xlsx")
    test_path = data_config.get("test_path", "data/datasets/Xibei_Typical_Data.xlsx")
    noise_config = data_config.get("noise_config", None)
    
    # 环境配置
    env_config = config.get("environment", {})
    sell_price = env_config.get("sell_price", 0.372)
    
    # 创建数据生成器
    train_gen = MicroGridDataGenerator(
        file_path=train_path,
        noise_config=noise_config
    )
    test_gen = MicroGridDataGenerator(
        file_path=test_path,
        noise_config=None
    )
    
    # 创建环境
    train_env = MicroGridEnv(
        data_generator=train_gen,
        sell_price=sell_price,
        wt_max=env_config.get("wt_max", 10.0),
        pv_max=env_config.get("pv_max", 5.0),
        load_max=env_config.get("load_max", 15.0),
        w1=env_config.get("w1", 0.5),
        w2=env_config.get("w2", 0.5),
        reward_scale=env_config.get("reward_scale", 0.001)
    )
    train_env = Monitor(train_env)
    
    test_env = MicroGridEnv(
        data_generator=test_gen,
        sell_price=sell_price,
        wt_max=env_config.get("wt_max", 10.0),
        pv_max=env_config.get("pv_max", 5.0),
        load_max=env_config.get("load_max", 15.0),
        w1=env_config.get("w1", 0.5),
        w2=env_config.get("w2", 0.5),
        reward_scale=env_config.get("reward_scale", 0.001)
    )
    test_env = Monitor(test_env)
    
    return train_env, test_env


def create_model(train_env, config: Config):
    """
    创建PPO模型
    
    参数:
        train_env: 训练环境
        config: 配置对象
        
    返回:
        PPO模型
    """
    algo_config = config.get("algorithm", {})
    network_config = config.get("network", {})
    training_config = config.get("training", {})
    
    # 网络配置
    policy_kwargs = dict(
        features_extractor_class=CustomCNN,
        features_extractor_kwargs=dict(
            features_dim=network_config.get("features_dim", 256)
        ),
    )
    
    # 创建模型
    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        policy_kwargs=policy_kwargs,
        verbose=1,
        tensorboard_log=training_config.get("tensorboard_log", "./logs/ppo_microgrid/"),
        learning_rate=algo_config.get("learning_rate", 1e-4),
        n_steps=algo_config.get("n_steps", 2048),
        batch_size=algo_config.get("batch_size", 64),
        n_epochs=algo_config.get("n_epochs", 10),
        gamma=algo_config.get("gamma", 0.97),
        gae_lambda=algo_config.get("gae_lambda", 0.95),
        clip_range=algo_config.get("clip_range", 0.2),
        ent_coef=algo_config.get("ent_coef", 0.01),
        vf_coef=algo_config.get("vf_coef", 0.5),
        max_grad_norm=algo_config.get("max_grad_norm", 0.5),
        device=training_config.get("device", "cuda"),
        seed=training_config.get("seed", None),
    )
    
    return model


def train(config: Config, args):
    """
    主训练函数
    
    参数:
        config: 配置对象
        args: 命令行参数
    """
    print("=" * 60)
    print("开始微电网强化学习训练")
    print("=" * 60)
    
    # 创建环境
    print("\n[1/4] 创建环境...")
    train_env, test_env = create_envs(config)
    print("环境创建完成!")
    
    # 创建模型
    print("\n[2/4] 创建PPO模型...")
    model = create_model(train_env, config)
    print("模型创建完成!")
    print(f"模型参数数量: {sum(p.numel() for p in model.policy.parameters())}")
    
    # 配置
    training_config = config.get("training", {})
    eval_config = config.get("evaluation", {})
    save_config = config.get("save", {})
    logging_config = config.get("logging", {})
    
    # 创建回调
    print("\n[3/4] 设置回调函数...")
    callbacks = []
    
    # EvalCallback
    eval_callback = EvalCallback(
        test_env,
        best_model_save_path=save_config.get("best_model_path", "./models/best/"),
        log_path="./logs/eval_results/",
        eval_freq=training_config.get("eval_freq", 5000),
        deterministic=eval_config.get("deterministic", True),
        render=eval_config.get("render", False),
        n_eval_episodes=eval_config.get("n_eval_episodes", 5),
    )
    callbacks.append(eval_callback)
    
    # CheckpointCallback
    checkpoint_callback = CheckpointCallback(
        save_freq=training_config.get("save_freq", 10000),
        save_path=save_config.get("save_dir", "./models/saved/"),
        name_prefix="ppo_microgrid",
    )
    callbacks.append(checkpoint_callback)
    
    print("回调函数设置完成!")
    
    # 初始化日志记录器
    print("\n[4/4] 初始化日志系统...")
    logger = Logger(
        project_name=logging_config.get("project_name", "microgrid-rl"),
        run_name=args.run_name or logging_config.get("run_name"),
        use_wandb=args.use_wandb or logging_config.get("use_wandb", False),
        use_tensorboard=logging_config.get("use_tensorboard", True),
        tensorboard_log=training_config.get("tensorboard_log", "./logs/ppo_microgrid/"),
        config=config.to_dict()
    )
    print("日志系统初始化完成!")
    
    # 开始训练
    print("\n" + "=" * 60)
    print("开始训练!")
    print(f"总训练步数: {training_config.get('total_timesteps', 5_000_000)}")
    print(f"设备: {training_config.get('device', 'cuda')}")
    print("=" * 60 + "\n")
    
    try:
        model.learn(
            total_timesteps=training_config.get("total_timesteps", 5_000_000),
            callback=callbacks,
            tb_log_name=logging_config.get("run_name", "PPO_run"),
            progress_bar=True,
        )
        
        # 保存最终模型
        final_model_path = "ppo_microgrid_final"
        model.save(final_model_path)
        print(f"\n最终模型已保存到: {final_model_path}")
        
        # 记录模型为artifact（如果使用wandb）
        logger.log_artifact(f"{final_model_path}.zip", artifact_type="model")
        
    except KeyboardInterrupt:
        print("\n训练被用户中断")
        # 保存中断时的模型
        model.save("ppo_microgrid_interrupted")
        print("中断模型已保存到: ppo_microgrid_interrupted")
    
    finally:
        # 关闭环境
        train_env.close()
        test_env.close()
        logger.close()
        print("\n训练完成，资源已清理")


def main():
    parser = argparse.ArgumentParser(description='微电网强化学习训练')
    parser.add_argument('--config', type=str, default='configs/ppo_config.yaml',
                        help='配置文件路径')
    parser.add_argument('--use-wandb', action='store_true',
                        help='启用wandb日志记录')
    parser.add_argument('--run-name', type=str, default=None,
                        help='运行名称')
    parser.add_argument('--device', type=str, default=None,
                        help='训练设备 (cuda/cpu)')
    parser.add_argument('--total-timesteps', type=int, default=None,
                        help='总训练步数')
    
    args = parser.parse_args()
    
    # 加载配置
    if not os.path.exists(args.config):
        print(f"错误: 配置文件不存在: {args.config}")
        print("使用默认配置")
        config = Config({})
    else:
        config = load_config(args.config)
        print(f"已加载配置文件: {args.config}")
    
    # 命令行参数覆盖配置
    if args.device:
        config.set("training.device", args.device)
    if args.total_timesteps:
        config.set("training.total_timesteps", args.total_timesteps)
    
    # 开始训练
    train(config, args)


if __name__ == '__main__':
    main()
