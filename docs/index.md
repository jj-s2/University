# MicroGrid-RL 文档

欢迎来到 MicroGrid-RL 文档！

## 快速导航

- [快速开始](tutorial_quickstart.md) - 5分钟上手教程
- [API参考](api_reference.md) - 完整的API文档
- [开发指南](development_guide.md) - 贡献代码指南
- [部署手册](deployment_guide.md) - 生产环境部署

## 项目概述

MicroGrid-RL 是一个基于深度强化学习的智能微电网能量管理系统，使用 PPO、SAC 等先进算法，实现微电网中柴油发电机、储能系统、可再生能源和电网之间的协调优化调度。

## 核心特性

- 🎯 **多能源协调调度**: 风电、光伏、柴油机、储能、电网的协同优化
- 🧠 **深度强化学习**: 基于 Stable-Baselines3 的 PPO/SAC 算法实现
- ⚡ **实时能量管理**: 24小时滚动优化，支持日前调度和实时调度
- 💰 **经济环保双目标**: 同时优化经济成本和环境成本
- 🔒 **约束安全保证**: SOC约束、功率平衡、设备运行限制

## 系统架构

```
┌─────────────────────────────────────────────────────────┐
│                    MicroGrid-RL                         │
├─────────────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │   LSTM预测   │  │  PPO调度决策 │  │  集成系统    │  │
│  │   模块       │  │   模块       │  │   模块       │  │
│  └──────────────┘  └──────────────┘  └──────────────┘  │
│           │                │                │          │
│           ▼                ▼                ▼          │
│  ┌──────────────────────────────────────────────────┐  │
│  │              微电网环境 (Gymnasium)               │  │
│  └──────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

## 安装

```bash
pip install microgrid-rl
```

## 快速示例

```python
from microgrid_rl import MicroGridEnv
from stable_baselines3 import PPO

# 创建环境
env = MicroGridEnv()

# 训练模型
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=100000)

# 评估模型
obs, info = env.reset()
for _ in range(24):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, truncated, info = env.step(action)
    if done:
        break
```

## 贡献

我们欢迎所有形式的贡献！请查看 [CONTRIBUTING.md](../CONTRIBUTING.md) 了解详情。

## 许可证

本项目采用 [MIT 许可证](../LICENSE) 开源。
