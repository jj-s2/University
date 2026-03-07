# MicroGrid-RL: 基于深度强化学习的智能微电网能量管理系统

[![CI](https://github.com/yourusername/microgrid-rl/workflows/CI/badge.svg)](https://github.com/yourusername/microgrid-rl/actions)
[![codecov](https://codecov.io/gh/yourusername/microgrid-rl/branch/main/graph/badge.svg)](https://codecov.io/gh/yourusername/microgrid-rl)
[![PyPI version](https://badge.fury.io/py/microgrid-rl.svg)](https://badge.fury.io/py/microgrid-rl)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

[English](README_EN.md) | 简体中文

## 项目简介

MicroGrid-RL 是一个基于深度强化学习的智能微电网能量管理系统，使用 PPO、SAC 等先进算法，实现微电网中柴油发电机、储能系统、可再生能源和电网之间的协调优化调度。

### 核心特性

- 🎯 **多能源协调调度**: 风电、光伏、柴油机、储能、电网的协同优化
- 🧠 **深度强化学习**: 基于 Stable-Baselines3 的 PPO/SAC 算法实现
- ⚡ **实时能量管理**: 24小时滚动优化，支持日前调度和实时调度
- 💰 **经济环保双目标**: 同时优化经济成本和环境成本
- 🔒 **约束安全保证**: SOC约束、功率平衡、设备运行限制
- 🔮 **LSTM气候预测**: 基于历史气象数据预测未来24小时气候条件

## 快速开始

### 安装

```bash
# 使用 pip 安装
pip install microgrid-rl

# 或从源码安装
git clone https://github.com/yourusername/microgrid-rl.git
cd microgrid-rl
pip install -e .
```

### 快速示例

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

## 主要组件

### 1. 微电网环境 (`environments/`)

基于 Gymnasium 的微电网仿真环境：

- **状态空间**: 78维（当前时刻特征 + 未来24小时预测）
- **动作空间**: 2维（柴油机功率 + 储能功率）
- **奖励函数**: 经济成本 + 环境成本 + 约束惩罚

### 2. LSTM气候预测 (`lstm_climate_predictor/`)

基于LSTM的气候预测模块：

- **输入**: 历史24小时气象数据
- **输出**: 未来24小时风电、光伏、负荷预测
- **集成**: 与PPO模型无缝集成

### 3. PPO调度模型 (`models/agents/`)

基于PPO的调度决策模型：

- **算法**: Proximal Policy Optimization
- **策略网络**: MLP with 2 hidden layers (256x256)
- **训练**: 支持多场景训练和模型保存

### 4. 集成系统 (`integrated_microgrid_system/`)

端到端集成系统：

- **气候预测**: LSTM模型预测未来气象
- **调度决策**: PPO模型生成最优调度
- **可视化**: 完整的预测和调度结果可视化

## 项目结构

```
microgrid-rl/
├── src/microgrid_rl/           # 源代码
│   ├── environments/           # 微电网环境
│   ├── models/                 # 模型定义
│   ├── lstm_climate_predictor/ # LSTM预测模块
│   ├── integrated_microgrid_system/ # 集成系统
│   └── data/                   # 数据处理
├── tests/                      # 测试代码
├── docs/                       # 文档
├── configs/                    # 配置文件
├── data/datasets/              # 数据集
├── models/                     # 预训练模型
├── requirements.txt            # 依赖
├── pyproject.toml              # 项目配置
└── README.md                   # 本文件
```

## 文档

- [快速开始指南](docs/tutorial_quickstart.md)
- [API参考文档](docs/api_reference.md)
- [开发指南](docs/development_guide.md)
- [部署手册](docs/deployment_guide.md)

## 训练模型

### 训练PPO模型

```bash
python -m microgrid_rl.scripts.train \
    --config configs/ppo_config_scheme2.yaml \
    --output models/scheme2
```

### 评估模型

```bash
python -m microgrid_rl.scripts.evaluate \
    --model models/scheme2/best/best_model.zip \
    --episodes 10
```

## 性能指标

| 指标 | 数值 |
|------|------|
| 平均日运行成本 | ¥1,500-2,000 |
| 可再生能源利用率 | 75-85% |
| 柴油机使用时长 | 8-12小时/天 |
| SOC维持范围 | 20%-80% |

## 贡献指南

我们欢迎所有形式的贡献！请查看 [CONTRIBUTING.md](CONTRIBUTING.md) 了解详情。

### 开发设置

```bash
# 克隆仓库
git clone https://github.com/yourusername/microgrid-rl.git
cd microgrid-rl

# 创建虚拟环境
conda create -n microgrid python=3.10
conda activate microgrid

# 安装开发依赖
pip install -e ".[dev]"

# 运行测试
make test
```

## 许可证

本项目采用 [MIT 许可证](LICENSE) 开源。

## 引用

如果本项目对您的研究有帮助，请引用：

```bibtex
@software{microgrid_rl,
  author = {Your Name},
  title = {MicroGrid-RL: Deep Reinforcement Learning for Smart Microgrid Energy Management},
  url = {https://github.com/yourusername/microgrid-rl},
  year = {2024}
}
```

## 联系方式

- 项目主页: https://github.com/yourusername/microgrid-rl
- 问题反馈: https://github.com/yourusername/microgrid-rl/issues
- 邮箱: your.email@example.com

## 致谢

感谢以下开源项目的支持：

- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)
- [Gymnasium](https://github.com/Farama-Foundation/Gymnasium)
- [PyTorch](https://pytorch.org/)

---

**免责声明**: 本项目仅供学术研究使用，实际应用请根据具体情况进行调整。
