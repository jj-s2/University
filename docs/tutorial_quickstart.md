# 快速开始指南

本指南将帮助您在5分钟内上手 MicroGrid-RL。

## 📦 安装

### 方式1：使用 pip 安装

```bash
pip install -e .
```

### 方式2：从源码安装

```bash
git clone https://github.com/yourusername/microgrid-rl.git
cd microgrid-rl
pip install -r requirements.txt
```

## 🚀 第一个示例

### 1. 基础训练

```python
from stable_baselines3 import PPO
from environments.microgrid_env import MicroGridEnv
from data.data_generator import MicroGridDataGenerator

# 创建数据生成器
data_gen = MicroGridDataGenerator("data/datasets/ZhangJiakou_Data.xlsx")

# 创建环境
env = MicroGridEnv(data_generator=data_gen)

# 创建模型
model = PPO("MlpPolicy", env, verbose=1)

# 训练
model.learn(total_timesteps=100000)

# 保存
model.save("my_first_model")
```

### 2. 模型评估

```python
# 加载模型
model = PPO.load("my_first_model")

# 评估
obs, info = env.reset()
for _ in range(24):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, truncated, info = env.step(action)
    if done:
        break

print(f"总成本: {info['total_cost']:.2f} 元")
```

### 3. 使用命令行工具

```bash
# 训练
python scripts/train.py --config configs/ppo_config.yaml

# 评估
python scripts/evaluate.py --model-path models/best_model.zip

# 可视化
python scripts/visualize.py --model-path models/best_model.zip
```

## 📊 理解结果

### 关键指标

| 指标 | 说明 | 目标值 |
|------|------|--------|
| 每日总成本 | 经济+环境成本 | 越低越好 |
| 奖励 | 负的成本 | 接近0越好 |
| SOC范围 | 20%-80% | 必须遵守 |
| 功率平衡 | 发电=用电 | 必须满足 |

### 可视化图表

- **24小时调度图**：展示各设备的运行状态
- **功率平衡图**：展示发电与负荷的匹配
- **成本分解图**：展示经济成本和环境成本
- **SOC轨迹图**：展示电池状态变化

## 🎯 下一步

- [自定义配置](tutorial_configuration.md)
- [高级训练技巧](tutorial_advanced.md)
- [API文档](api.md)

## ❓ 常见问题

**Q: 训练需要多长时间？**
A: 100万步约需1小时（GPU）或2-3小时（CPU）。

**Q: 需要多少内存？**
A: 建议至少8GB RAM，GPU训练需要4GB+显存。

**Q: 支持哪些算法？**
A: 目前支持PPO、SAC、TD3等Stable-Baselines3提供的算法。
