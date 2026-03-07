"""
快速开始示例
展示如何使用 MicroGrid-RL 进行基本的训练和评估
"""

import sys
sys.path.append('..')

from stable_baselines3 import PPO
from environments.microgrid_env import MicroGridEnv
from data.data_generator import MicroGridDataGenerator


def main():
    """快速开始示例"""
    print("=" * 60)
    print("MicroGrid-RL 快速开始示例")
    print("=" * 60)
    
    # 1. 创建数据生成器
    print("\n[1/4] 创建数据生成器...")
    data_gen = MicroGridDataGenerator(
        file_path="data/datasets/ZhangJiakou_Data.xlsx"
    )
    
    # 2. 创建环境
    print("[2/4] 创建微电网环境...")
    env = MicroGridEnv(
        data_generator=data_gen,
        wt_max=0.4,
        pv_max=0.5,
        load_max=0.6
    )
    
    # 3. 创建并训练模型（简化版，仅10000步用于演示）
    print("[3/4] 创建PPO模型...")
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=128,
        device="cpu"
    )
    
    print("开始训练（10000步用于演示）...")
    model.learn(total_timesteps=10000)
    
    # 4. 评估模型
    print("\n[4/4] 评估模型...")
    obs, info = env.reset()
    total_reward = 0
    
    for step in range(24):
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        
        if done or truncated:
            break
    
    print(f"总奖励: {total_reward:.2f}")
    print(f"每日成本: {info.get('total_cost', 0):.2f} 元")
    
    # 5. 保存模型
    model.save("quick_start_model")
    print("\n模型已保存到: quick_start_model")
    
    env.close()
    print("\n示例运行完成！")


if __name__ == "__main__":
    main()
