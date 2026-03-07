# 微电网集成调度系统 - LSTM气候预测与PPO强化学习

## 项目概述

本项目实现了一个完整的微电网调度系统，结合了：
- **LSTM深度学习模型**：用于基于历史气象数据预测未来24小时的气候条件（风电、光伏、负荷）
- **PPO强化学习模型**：用于根据气候预测结果生成最优的微电网调度决策
- **端到端集成**：从气候预测到调度决策的完整自动化流程

## 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                    微电网集成调度系统                            │
├─────────────────────────────────────────────────────────────────┤
│  ┌──────────────────┐      ┌──────────────────┐                │
│  │  LSTM气候预测器   │ ───> │  PPO调度决策器    │                │
│  │                  │      │                  │                │
│  │ • 历史气象数据   │      │ • 气候预测输入   │                │
│  │ • 特征工程      │      │ • 动作决策      │                │
│  │ • 24小时预测    │      │ • 功率调度      │                │
│  └──────────────────┘      └──────────────────┘                │
│           │                         │                          │
│           ▼                         ▼                          │
│  ┌──────────────────┐      ┌──────────────────┐                │
│  │  气象预测结果    │      │  调度决策输出    │                │
│  │  (WT/PV/Load)   │      │  (DG/储能/电网)  │                │
│  └──────────────────┘      └──────────────────┘                │
└─────────────────────────────────────────────────────────────────┘
```

## 主要组件

### 1. LSTM气候预测模块 (`lstm_climate_predictor/`)

#### 数据处理器 (`data_processor.py`)
- 加载张家口2023年小时气象数据
- 特征工程：时间周期性编码、衍生特征计算
- 数据归一化和序列化
- 训练/验证/测试集划分

#### LSTM模型 (`lstm_model.py`)
- 多层LSTM编码器
- 注意力机制（可选）
- 全连接解码器
- 支持双向LSTM和Sequence-to-Sequence架构

#### 训练器 (`trainer.py`)
- 完整的训练循环
- 早停机制
- 学习率调度
- TensorBoard日志
- 模型检查点保存

#### 预测器 (`predictor.py`)
- 加载训练好的模型
- 实时气候预测
- 转换为PPO模型输入格式
- 生成78维观测向量

### 2. 集成系统模块 (`integrated_microgrid_system/`)

#### 系统核心 (`system_core.py`)
- 加载LSTM和PPO模型
- 实时气候预测
- 调度决策生成
- 状态管理
- 仿真运行

#### 可视化器 (`visualizer.py`)
- 气候预测结果可视化
- 调度决策可视化
- 系统运行总览
- 综合报告生成

### 3. 训练和运行脚本

#### 训练LSTM模型 (`train_lstm_climate.py`)
```bash
python train_lstm_climate.py --epochs 50 --batch-size 32
```

#### 运行集成系统 (`run_integrated_system.py`)
```bash
# 运行完整集成系统
python run_integrated_system.py --mode run --hours 24

# 训练LSTM模型
python run_integrated_system.py --mode train --epochs 50

# 训练并运行
python run_integrated_system.py --mode train-and-run --epochs 50 --hours 24
```

#### 演示脚本 (`demo_integrated_system.py`)
```bash
python demo_integrated_system.py
```

## 数据说明

### 输入气象数据
- **文件**: `zhangjiakou_hourly_meteorological_data_2023.xlsx`
- **时间范围**: 2023年全年（8760小时）
- **特征**: 22列，包括：
  - 位置信息：经纬度、海拔
  - 时间信息：datetime、year、month、day、hour
  - 太阳辐射：GHI、DNI、DHI、ClearSky_GHI
  - 气象数据：温度、露点温度、风速（10m/50m/100m）、风向、相对湿度、气压、降水量

### 预测目标
- GHI_Wh_m2：全球水平辐射（影响光伏）
- DNI_Wh_m2：直接法向辐射
- Temperature_2m_C：2米温度
- WindSpeed_10m/50m/100m_m_s：风速（影响风电）
- RelativeHumidity_2m_pct：相对湿度

### 输出转换
LSTM预测结果转换为PPO模型可用的格式：
- WT_norm：风电功率归一化（24小时）
- PV_norm：光伏功率归一化（24小时）
- Load_norm：负荷归一化（24小时）

## 模型配置

### LSTM模型配置
```python
{
    "input_dim": 20,          # 输入特征维度
    "hidden_dim": 128,        # LSTM隐藏层维度
    "num_layers": 2,          # LSTM层数
    "output_dim": 7,          # 输出目标维度
    "prediction_horizon": 24, # 预测步长（小时）
    "dropout": 0.2,           # Dropout比率
    "use_attention": True     # 使用注意力机制
}
```

### PPO模型配置
- 使用已有训练好的模型：`models/scheme2/best/best_model.zip`
- 观测空间：78维
  - 当前时刻特征：6维 [t/24, WT_norm, PV_norm, Load_norm, SOC_norm, DG_prev_norm]
  - 未来24时刻预测：72维 [WT_norm(24), PV_norm(24), Load_norm(24)]
- 动作空间：2维 [P_DG, P_battery]

## 使用示例

### 1. 训练LSTM模型
```python
from train_lstm_climate import train_lstm_model

trainer, processor, config = train_lstm_model(
    data_path='zhangjiakou_hourly_meteorological_data_2023.xlsx',
    sequence_length=24,
    prediction_horizon=24,
    hidden_dim=128,
    num_layers=2,
    batch_size=32,
    learning_rate=1e-3,
    epochs=50
)
```

### 2. 使用LSTM进行预测
```python
from lstm_climate_predictor.predictor import ClimatePredictor

predictor = ClimatePredictor(
    model_path='./climate_models/lstm_xxx/best_model.pth',
    scaler_path='./climate_models/lstm_xxx/scalers.pkl'
)

# 从DataFrame预测
predictions = predictor.predict_from_dataframe(weather_df)

# 转换为PPO格式
ppo_inputs = predictor.convert_to_ppo_format(predictions.values)
```

### 3. 运行集成系统
```python
from integrated_microgrid_system.system_core import IntegratedMicrogridSystem, SystemConfig

config = SystemConfig(
    ppo_model_path="models/scheme2/best/best_model.zip",
    lstm_model_path="./climate_models/lstm_xxx/best_model.pth",
    weather_data_path="zhangjiakou_hourly_meteorological_data_2023.xlsx"
)

system = IntegratedMicrogridSystem(config)

# 运行24小时仿真
history = system.run_simulation(n_hours=24)
```

## 训练结果

### LSTM模型训练结果
- **最佳验证损失**: 0.336706（第4轮）
- **测试集RMSE**: 0.807567
- **模型参数**: 304,809个
- **训练时间**: 约40秒（30轮，GPU）

### 模型性能
- R²分数: 0.53（验证集）
- RMSE: 0.58（验证集）
- MAE: 0.40（验证集）

## 可视化输出

系统生成以下可视化图表：
1. **气候预测图**: 风电、光伏、负荷的24小时预测
2. **调度决策图**: 柴油机功率、电池SOC、充放电功率
3. **系统总览图**: 综合展示预测和调度结果
4. **注意力权重图**: LSTM注意力机制的可视化（可选）

## 文件结构

```
microgrid/
├── lstm_climate_predictor/     # LSTM气候预测模块
│   ├── __init__.py
│   ├── data_processor.py       # 数据预处理
│   ├── lstm_model.py           # LSTM模型定义
│   ├── trainer.py              # 模型训练器
│   └── predictor.py            # 预测器
├── integrated_microgrid_system/ # 集成系统模块
│   ├── __init__.py
│   ├── system_core.py          # 系统核心
│   └── visualizer.py           # 可视化模块
├── train_lstm_climate.py       # LSTM训练脚本
├── run_integrated_system.py    # 集成系统运行脚本
├── demo_integrated_system.py   # 演示脚本
├── climate_models/             # 保存的LSTM模型
│   └── lstm_xxx/
│       ├── best_model.pth
│       ├── scalers.pkl
│       └── model_config.json
├── climate_logs_lstm/          # 训练日志
└── visualizations/             # 可视化输出
```

## 依赖要求

```
torch>=1.10.0
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0
seaborn>=0.11.0
stable-baselines3>=2.0.0
gymnasium>=0.28.0
scikit-learn
openpyxl
```

## 注意事项

1. **GPU支持**: 训练脚本自动检测CUDA，优先使用GPU
2. **内存要求**: 处理8760小时数据需要约2GB内存
3. **特征工程**: 原始气象数据需要经过特征工程才能用于预测
4. **模型兼容性**: LSTM输出需要转换为PPO输入格式（78维观测向量）

## 未来改进方向

1. **模型优化**:
   - 尝试Transformer架构
   - 增加更多气象特征
   - 多步预测优化

2. **系统集成**:
   - 实时数据接口
   - 在线学习机制
   - 多模型集成

3. **可视化**:
   - Web界面
   - 实时监控
   - 交互式分析

## 作者

本项目基于微电网强化学习框架，增加了LSTM气候预测模块。

## 许可证

MIT License
