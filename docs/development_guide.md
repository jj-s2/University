# 开发指南

本文档为 MicroGrid-RL 项目的开发指南，包含代码规范、提交规范、测试要求等内容。

## 开发环境设置

### 1. 克隆仓库

```bash
git clone https://github.com/yourusername/microgrid-rl.git
cd microgrid-rl
```

### 2. 创建虚拟环境

```bash
conda create -n microgrid python=3.10
conda activate microgrid
```

### 3. 安装开发依赖

```bash
pip install -e ".[dev]"
```

## 代码规范

### Python代码风格

我们使用以下工具保证代码质量：

- **Black**: 代码格式化
- **isort**: 导入排序
- **flake8**: 代码检查
- **mypy**: 类型检查

### 格式化代码

```bash
# 格式化所有代码
make format

# 或手动运行
black src/microgrid_rl tests
isort src/microgrid_rl tests
```

### 代码检查

```bash
# 运行所有检查
make lint

# 或手动运行
flake8 src/microgrid_rl tests
mypy src/microgrid_rl
```

## 文档字符串规范

使用 Google 风格的文档字符串：

```python
def train_model(
    env: MicroGridEnv,
    total_timesteps: int,
    learning_rate: float = 3e-4
) -> PPO:
    """训练PPO模型。

    Args:
        env: 微电网环境实例
        total_timesteps: 总训练步数
        learning_rate: 学习率，默认3e-4

    Returns:
        训练好的PPO模型

    Raises:
        ValueError: 当参数无效时

    Example:
        >>> env = MicroGridEnv()
        >>> model = train_model(env, total_timesteps=100000)
    """
    pass
```

## 测试规范

### 编写测试

所有新功能必须包含测试：

```python
# tests/test_environment.py
import pytest
from microgrid_rl import MicroGridEnv


def test_environment_reset():
    """测试环境重置功能"""
    env = MicroGridEnv()
    obs, info = env.reset()
    
    assert obs is not None
    assert len(obs) == 78  # 观测空间维度
    assert isinstance(info, dict)


def test_environment_step():
    """测试环境步进功能"""
    env = MicroGridEnv()
    obs, info = env.reset()
    
    action = env.action_space.sample()
    obs, reward, done, truncated, info = env.step(action)
    
    assert obs is not None
    assert isinstance(reward, float)
    assert isinstance(done, bool)
```

### 运行测试

```bash
# 运行所有测试
make test

# 运行测试并生成覆盖率报告
make test-cov

# 运行特定测试
pytest tests/test_environment.py -v
```

## 提交规范

### 提交信息格式

使用 [Conventional Commits](https://www.conventionalcommits.org/) 规范：

```
<type>(<scope>): <subject>

<body>

<footer>
```

### 类型说明

- **feat**: 新功能
- **fix**: 修复bug
- **docs**: 文档更新
- **style**: 代码格式（不影响功能）
- **refactor**: 重构
- **test**: 测试相关
- **chore**: 构建过程或辅助工具变动

### 示例

```bash
# 新功能
git commit -m "feat(env): 添加多目标优化支持

- 添加经济成本和环境成本双目标
- 实现Pareto前沿计算
- 更新奖励函数

Closes #123"

# 修复bug
git commit -m "fix(model): 修复LSTM预测维度错误

预测输出维度与预期不符，导致PPO输入错误。

Fixes #456"

# 文档更新
git commit -m "docs: 更新API文档和示例代码"
```

## 分支管理

### 分支命名规范

- `main`: 主分支，稳定版本
- `develop`: 开发分支
- `feature/<name>`: 功能分支
- `bugfix/<name>`: 修复分支
- `hotfix/<name>`: 紧急修复分支

### 工作流程

1. 从 `develop` 创建功能分支
2. 开发完成后提交 PR 到 `develop`
3. 代码审查通过后合并
4. 定期将 `develop` 合并到 `main` 发布新版本

## 版本发布

### 版本号规范

使用 [Semantic Versioning](https://semver.org/lang/zh-CN/)：

- `MAJOR.MINOR.PATCH`
- MAJOR: 不兼容的API修改
- MINOR: 向下兼容的功能新增
- PATCH: 向下兼容的问题修复

### 发布流程

1. 更新 `pyproject.toml` 中的版本号
2. 更新 `CHANGELOG.md`
3. 创建 git tag
4. 构建并上传包

```bash
# 构建包
make build

# 上传到PyPI
make upload
```

## 调试技巧

### 使用日志

```python
import logging

logger = logging.getLogger(__name__)

# 不同级别的日志
logger.debug("调试信息")
logger.info("一般信息")
logger.warning("警告信息")
logger.error("错误信息")
```

### 使用断点

```python
import pdb; pdb.set_trace()

# 或使用IPython
from IPython import embed; embed()
```

## 性能优化

### 分析性能瓶颈

```python
import cProfile
import pstats

profiler = cProfile.Profile()
profiler.enable()

# 运行代码
model.learn(total_timesteps=10000)

profiler.disable()
stats = pstats.Stats(profiler)
stats.sort_stats('cumulative')
stats.print_stats(20)
```

## 常见问题

### Q: 如何添加新的环境？

A: 继承 `MicroGridEnv` 类，重写必要的方法：

```python
from microgrid_rl.environments import MicroGridEnv

class CustomMicroGridEnv(MicroGridEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 自定义初始化
    
    def _calculate_reward(self, action):
        # 自定义奖励函数
        pass
```

### Q: 如何添加新的算法？

A: 在 `models/agents/` 目录下创建新的智能体类：

```python
from stable_baselines3 import SAC

class SACAgent:
    def __init__(self, env, **kwargs):
        self.model = SAC("MlpPolicy", env, **kwargs)
    
    def train(self, total_timesteps):
        self.model.learn(total_timesteps=total_timesteps)
```

## 获取帮助

- 查看 [GitHub Issues](https://github.com/yourusername/microgrid-rl/issues)
- 阅读 [API文档](api_reference.md)
- 加入讨论组

## 参考资源

- [Python代码风格指南](https://peps.python.org/pep-0008/)
- [Google Python风格指南](https://google.github.io/styleguide/pyguide.html)
- [Conventional Commits](https://www.conventionalcommits.org/)
- [Semantic Versioning](https://semver.org/)
