"""
MicroGrid-RL: 基于深度强化学习的智能微电网能量管理系统

本包提供了微电网调度的强化学习解决方案，包括：
- 微电网环境建模
- PPO/SAC等强化学习算法
- LSTM气候预测
- 集成调度系统

Example:
    >>> from microgrid_rl import MicroGridEnv
    >>> from microgrid_rl.models.agents import PPOAgent
    >>> 
    >>> env = MicroGridEnv()
    >>> agent = PPOAgent(env)
    >>> agent.train(total_timesteps=100000)
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

from microgrid_rl.environments.microgrid_env import MicroGridEnv
from microgrid_rl.data.data_generator import MicroGridDataGenerator

__all__ = [
    "MicroGridEnv",
    "MicroGridDataGenerator",
]
