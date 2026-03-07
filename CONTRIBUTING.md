# 贡献指南

感谢您对 MicroGrid-RL 项目的关注！我们欢迎各种形式的贡献，包括但不限于：

- 报告问题
- 提出功能建议
- 提交代码修复
- 改进文档
- 分享使用经验

## 如何贡献

### 报告问题

如果您发现了 bug 或有功能建议，请通过 [GitHub Issues](https://github.com/yourusername/microgrid-rl/issues) 提交。

提交问题时，请包含以下信息：

- 问题描述
- 复现步骤
- 期望行为
- 实际行为
- 环境信息（Python版本、操作系统等）
- 相关代码或日志

### 提交代码

#### 1. Fork 仓库

```bash
# 点击 GitHub 页面的 Fork 按钮
# 然后克隆您的 fork
git clone https://github.com/YOUR_USERNAME/microgrid-rl.git
cd microgrid-rl
```

#### 2. 创建分支

```bash
git checkout -b feature/your-feature-name
# 或
git checkout -b bugfix/issue-number
```

#### 3. 开发

- 遵循 [开发指南](docs/development_guide.md) 中的代码规范
- 编写测试
- 更新文档

#### 4. 提交更改

```bash
git add .
git commit -m "feat: 添加新功能描述"
```

请使用 [Conventional Commits](https://www.conventionalcommits.org/) 规范编写提交信息。

#### 5. 推送并创建 PR

```bash
git push origin feature/your-feature-name
```

然后在 GitHub 上创建 Pull Request。

### PR 审查流程

1. **自动化检查**: CI 会自动运行测试和代码检查
2. **代码审查**: 维护者会审查代码质量和设计
3. **修改反馈**: 根据反馈进行修改
4. **合并**: 审查通过后合并到主分支

## 开发设置

### 环境准备

```bash
# 克隆仓库
git clone https://github.com/yourusername/microgrid-rl.git
cd microgrid-rl

# 创建虚拟环境
conda create -n microgrid python=3.10
conda activate microgrid

# 安装开发依赖
pip install -e ".[dev]"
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

### 代码检查

```bash
# 格式化代码
make format

# 运行代码检查
make lint
```

## 代码规范

### Python 代码风格

- 遵循 [PEP 8](https://peps.python.org/pep-0008/) 规范
- 使用 [Black](https://black.readthedocs.io/) 格式化代码
- 使用 [isort](https://pycqa.github.io/isort/) 排序导入
- 使用 [Google 风格](https://google.github.io/styleguide/pyguide.html) 文档字符串

### 提交信息规范

```
<type>(<scope>): <subject>

<body>

<footer>
```

类型说明：

- `feat`: 新功能
- `fix`: 修复 bug
- `docs`: 文档更新
- `style`: 代码格式（不影响功能）
- `refactor`: 重构
- `test`: 测试相关
- `chore`: 构建过程或辅助工具变动

示例：

```bash
git commit -m "feat(env): 添加多目标优化支持

- 添加经济成本和环境成本双目标
- 实现Pareto前沿计算
- 更新奖励函数

Closes #123"
```

## 文档贡献

文档改进也是非常受欢迎的贡献！

### 文档位置

- `README.md`: 项目主文档
- `docs/`: 详细文档
- 代码中的文档字符串

### 文档规范

- 使用 Markdown 格式
- 保持语言简洁清晰
- 添加必要的代码示例
- 更新 CHANGELOG.md

## 测试要求

### 测试覆盖率

- 新功能必须有测试覆盖
- 保持测试覆盖率不低于 80%
- 关键路径必须有单元测试

### 测试类型

1. **单元测试**: 测试单个函数或类
2. **集成测试**: 测试模块间交互
3. **端到端测试**: 测试完整工作流程

## 发布流程

维护者按照以下流程发布新版本：

1. 更新 `CHANGELOG.md`
2. 更新版本号 (`pyproject.toml`)
3. 创建 git tag
4. 构建并上传包
5. 创建 GitHub Release

## 社区规范

### 行为准则

- 尊重所有贡献者
- 保持专业和友善
- 接受建设性批评
- 关注项目最佳利益

### 沟通渠道

- GitHub Issues: 问题报告和功能讨论
- GitHub Discussions: 一般性讨论
- Email: your.email@example.com

## 常见问题

### Q: 我需要签署 CLA 吗？

A: 目前不需要，但请确保您的贡献符合 MIT 许可证。

### Q: 我可以贡献什么？

A: 查看 [GitHub Issues](https://github.com/yourusername/microgrid-rl/issues) 中的 "good first issue" 标签。

### Q: 我的 PR 为什么被拒绝了？

A: 可能的原因：
- 代码质量不符合要求
- 缺少测试
- 文档不完整
- 与项目方向不符

### Q: 如何成为维护者？

A: 长期贡献者可以申请成为维护者。需要：
- 多个高质量的 PR
- 积极参与代码审查
- 帮助其他贡献者

## 获取帮助

如果您在贡献过程中遇到问题：

1. 查看 [开发指南](docs/development_guide.md)
2. 搜索 [GitHub Issues](https://github.com/yourusername/microgrid-rl/issues)
3. 创建新的 Issue 询问
4. 发送邮件到 your.email@example.com

## 致谢

感谢所有贡献者为 MicroGrid-RL 项目做出的贡献！

---

**注意**: 本贡献指南可能会随时更新，请定期查看最新版本。
