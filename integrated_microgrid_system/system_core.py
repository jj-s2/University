"""
集成微电网系统核心
整合LSTM气候预测器和PPO调度模型
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from datetime import datetime, timedelta
import json

# 添加项目路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import PPO
from environments.microgrid_env import MicroGridEnv
from data.data_generator import MicroGridDataGenerator
from lstm_climate_predictor.predictor import ClimatePredictor


@dataclass
class SystemConfig:
    """系统配置"""
    # PPO模型配置
    ppo_model_path: str = "models/scheme2/best/best_model.zip"
    
    # LSTM模型配置
    lstm_model_path: Optional[str] = None
    lstm_scaler_path: Optional[str] = None
    
    # 环境参数
    wt_max: float = 0.4
    pv_max: float = 0.5
    load_max: float = 0.6
    sell_price: float = 0.372
    
    # 储能参数
    soc_min: float = 0.2
    soc_max: float = 0.8
    soc_init: float = 0.5
    
    # 柴油机参数
    dg_min: float = 0.1
    dg_max: float = 0.5
    
    # 预测参数
    sequence_length: int = 24
    prediction_horizon: int = 24
    
    # 数据路径
    weather_data_path: str = "zhangjiakou_hourly_meteorological_data_2023.xlsx"


class IntegratedMicrogridSystem:
    """
    集成微电网系统
    
    功能:
    - 加载LSTM气候预测模型
    - 加载PPO调度模型
    - 实时气候预测
    - 微电网调度决策
    - 端到端集成推理
    """
    
    def __init__(self, config: SystemConfig = None):
        """
        初始化集成系统
        
        Args:
            config: 系统配置
        """
        self.config = config or SystemConfig()
        
        # 组件
        self.climate_predictor: Optional[ClimatePredictor] = None
        self.ppo_model: Optional[PPO] = None
        self.env: Optional[MicroGridEnv] = None
        
        # 状态
        self.current_time: int = 0
        self.current_soc: float = self.config.soc_init
        self.prev_dg_power: float = self.config.dg_min
        self.historical_weather: Optional[pd.DataFrame] = None
        self.current_predictions: Optional[Dict] = None
        
        # 历史记录
        self.operation_history: List[Dict] = []
        
        # 初始化
        self._initialize()
    
    def _initialize(self):
        """初始化系统组件"""
        print(f"\n{'='*70}")
        print("初始化集成微电网系统")
        print(f"{'='*70}\n")
        
        # 1. 加载LSTM气候预测器
        self._load_climate_predictor()
        
        # 2. 加载PPO模型
        self._load_ppo_model()
        
        # 3. 创建环境
        self._create_environment()
        
        # 4. 加载气象数据
        self._load_weather_data()
        
        print(f"\n{'='*70}")
        print("系统初始化完成")
        print(f"{'='*70}\n")
    
    def _load_climate_predictor(self):
        """加载LSTM气候预测器"""
        print("加载LSTM气候预测器...")
        
        # 查找最新的LSTM模型
        if self.config.lstm_model_path is None:
            model_dir = './climate_models'
            if os.path.exists(model_dir):
                # 找到最新的模型目录
                model_dirs = [d for d in os.listdir(model_dir) if d.startswith('lstm_')]
                if model_dirs:
                    latest_dir = sorted(model_dirs)[-1]
                    self.config.lstm_model_path = os.path.join(model_dir, latest_dir, 'best_model.pth')
                    self.config.lstm_scaler_path = os.path.join(model_dir, latest_dir, 'scalers.pkl')
        
        if self.config.lstm_model_path and os.path.exists(self.config.lstm_model_path):
            try:
                self.climate_predictor = ClimatePredictor(
                    model_path=self.config.lstm_model_path,
                    scaler_path=self.config.lstm_scaler_path
                )
                print(f"  ✓ LSTM模型已加载: {self.config.lstm_model_path}")
            except Exception as e:
                print(f"  ✗ 加载LSTM模型失败: {e}")
                self.climate_predictor = None
        else:
            print(f"  ! 未找到LSTM模型，将使用默认数据生成器")
            self.climate_predictor = None
    
    def _load_ppo_model(self):
        """加载PPO模型"""
        print("加载PPO调度模型...")
        
        if os.path.exists(self.config.ppo_model_path):
            try:
                self.ppo_model = PPO.load(self.config.ppo_model_path)
                print(f"  ✓ PPO模型已加载: {self.config.ppo_model_path}")
            except Exception as e:
                print(f"  ✗ 加载PPO模型失败: {e}")
                raise
        else:
            print(f"  ✗ PPO模型未找到: {self.config.ppo_model_path}")
            raise FileNotFoundError(f"PPO模型不存在: {self.config.ppo_model_path}")
    
    def _create_environment(self):
        """创建微电网环境"""
        print("创建微电网环境...")
        
        # 创建数据生成器（用于获取购电价格等）
        data_gen = MicroGridDataGenerator('data/datasets/ZhangJiakou_Data.xlsx')
        
        # 创建环境
        self.env = MicroGridEnv(
            data_generator=data_gen,
            wt_max=self.config.wt_max,
            pv_max=self.config.pv_max,
            load_max=self.config.load_max,
            sell_price=self.config.sell_price
        )
        
        print(f"  ✓ 环境已创建")
    
    def _load_weather_data(self):
        """加载气象数据"""
        print("加载气象数据...")
        
        if os.path.exists(self.config.weather_data_path):
            try:
                self.historical_weather = pd.read_excel(self.config.weather_data_path)
                if 'datetime' in self.historical_weather.columns:
                    self.historical_weather['datetime'] = pd.to_datetime(
                        self.historical_weather['datetime']
                    )
                print(f"  ✓ 气象数据已加载: {len(self.historical_weather)} 条记录")
            except Exception as e:
                print(f"  ✗ 加载气象数据失败: {e}")
                self.historical_weather = None
        else:
            print(f"  ! 气象数据文件未找到: {self.config.weather_data_path}")
            self.historical_weather = None
    
    def update_weather_history(self, new_weather_data: pd.DataFrame):
        """
        更新历史气象数据
        
        Args:
            new_weather_data: 新的气象数据
        """
        if self.historical_weather is None:
            self.historical_weather = new_weather_data
        else:
            self.historical_weather = pd.concat(
                [self.historical_weather, new_weather_data],
                ignore_index=True
            )
        
        # 只保留最近的数据（避免内存无限增长）
        max_history = self.config.sequence_length * 10
        if len(self.historical_weather) > max_history:
            self.historical_weather = self.historical_weather.iloc[-max_history:]
    
    def predict_climate(self) -> Optional[Dict]:
        """
        进行气候预测
        
        Returns:
            predictions: 预测结果字典
        """
        if self.climate_predictor is None:
            print("LSTM预测器未加载，无法预测")
            return None
        
        if self.historical_weather is None or len(self.historical_weather) < self.config.sequence_length:
            print("历史气象数据不足，无法预测")
            return None
        
        try:
            # 进行预测
            pred_df = self.climate_predictor.predict_from_dataframe(self.historical_weather)
            
            # 转换为PPO格式
            predictions = self.climate_predictor.convert_to_ppo_format(
                pred_df[self.climate_predictor.data_processor.target_columns].values,
                wt_max=self.config.wt_max,
                pv_max=self.config.pv_max,
                load_max=self.config.load_max
            )
            
            self.current_predictions = predictions
            return predictions
            
        except Exception as e:
            print(f"气候预测失败: {e}")
            return None
    
    def get_observation(self) -> Optional[np.ndarray]:
        """
        获取PPO模型的观测向量
        
        Returns:
            observation: 78维观测向量
        """
        if self.climate_predictor is not None and self.historical_weather is not None:
            try:
                observation = self.climate_predictor.get_ppo_observation(
                    current_time=self.current_time,
                    current_soc=self.current_soc,
                    prev_dg_power=self.prev_dg_power,
                    historical_weather=self.historical_weather,
                    wt_max=self.config.wt_max,
                    pv_max=self.config.pv_max,
                    load_max=self.config.load_max,
                    soc_min=self.config.soc_min,
                    soc_max=self.config.soc_max,
                    dg_max=self.config.dg_max
                )
                return observation
            except Exception as e:
                print(f"使用LSTM预测生成观测失败: {e}，回退到环境默认")
        
        # 回退：使用环境的默认观测
        if self.env is not None:
            obs, _ = self.env.reset()
            return obs
        
        return None
    
    def get_scheduling_action(self, observation: np.ndarray) -> np.ndarray:
        """
        获取调度动作
        
        Args:
            observation: 观测向量
            
        Returns:
            action: 调度动作 [P_DG, P_battery]
        """
        if self.ppo_model is None:
            raise ValueError("PPO模型未加载")
        
        action, _ = self.ppo_model.predict(observation, deterministic=True)
        return action
    
    def step(self, external_weather: Optional[pd.DataFrame] = None) -> Dict:
        """
        执行一个时间步
        
        Args:
            external_weather: 外部提供的新气象数据（可选）
            
        Returns:
            step_info: 步骤信息
        """
        # 1. 更新气象数据
        if external_weather is not None:
            self.update_weather_history(external_weather)
        
        # 2. 获取观测
        observation = self.get_observation()
        
        if observation is None:
            raise ValueError("无法获取观测向量")
        
        # 3. 获取调度动作
        action = self.get_scheduling_action(observation)
        
        # 4. 解析动作
        p_dg = self.config.dg_min + action[0] * (self.config.dg_max - self.config.dg_min)
        
        if action[1] >= 0:
            p_dis = action[1] * 0.5  # 放电
            p_ch = 0.0
        else:
            p_ch = -action[1] * 0.5  # 充电
            p_dis = 0.0
        
        # 5. 更新状态（简化模拟）
        # 更新SOC
        eta_ch = 0.9
        eta_dis = 0.93
        capacity = 0.5
        
        delta_soc = (eta_ch * p_ch - p_dis / eta_dis) / capacity
        self.current_soc = np.clip(
            self.current_soc + delta_soc,
            self.config.soc_min,
            self.config.soc_max
        )
        
        # 更新柴油机功率
        self.prev_dg_power = p_dg
        
        # 更新时间
        self.current_time = (self.current_time + 1) % 24
        
        # 6. 记录
        step_info = {
            'time': self.current_time,
            'action': action,
            'p_dg': p_dg,
            'p_ch': p_ch,
            'p_dis': p_dis,
            'soc': self.current_soc,
            'observation': observation,
            'predictions': self.current_predictions
        }
        
        self.operation_history.append(step_info)
        
        return step_info
    
    def run_simulation(
        self,
        n_hours: int = 24,
        external_weather_data: Optional[pd.DataFrame] = None
    ) -> List[Dict]:
        """
        运行仿真
        
        Args:
            n_hours: 仿真小时数
            external_weather_data: 外部气象数据
            
        Returns:
            history: 运行历史
        """
        print(f"\n{'='*70}")
        print(f"开始仿真: {n_hours} 小时")
        print(f"{'='*70}\n")
        
        history = []
        
        for hour in range(n_hours):
            print(f"Hour {hour+1}/{n_hours}")
            
            # 获取当前小时的气象数据
            weather_slice = None
            if external_weather_data is not None:
                start_idx = hour * 1
                end_idx = start_idx + 1
                if end_idx <= len(external_weather_data):
                    weather_slice = external_weather_data.iloc[start_idx:end_idx]
            
            # 执行步骤
            step_info = self.step(weather_slice)
            history.append(step_info)
            
            print(f"  Action: DG={step_info['p_dg']:.3f}, "
                  f"Battery={'+' if step_info['p_ch']>0 else '-'}{max(step_info['p_ch'], step_info['p_dis']):.3f}")
            print(f"  SOC: {step_info['soc']:.3f}")
        
        print(f"\n{'='*70}")
        print(f"仿真完成")
        print(f"{'='*70}\n")
        
        return history
    
    def reset(self):
        """重置系统状态"""
        self.current_time = 0
        self.current_soc = self.config.soc_init
        self.prev_dg_power = self.config.dg_min
        self.current_predictions = None
        self.operation_history = []
        
        if self.env is not None:
            self.env.reset()
        
        print("系统状态已重置")
    
    def get_system_status(self) -> Dict:
        """获取系统状态"""
        return {
            'current_time': self.current_time,
            'current_soc': self.current_soc,
            'prev_dg_power': self.prev_dg_power,
            'climate_predictor_loaded': self.climate_predictor is not None,
            'ppo_model_loaded': self.ppo_model is not None,
            'history_length': len(self.operation_history),
            'current_predictions': self.current_predictions
        }
    
    def save_operation_history(self, filepath: str):
        """保存运行历史"""
        # 转换为可序列化的格式
        serializable_history = []
        for record in self.operation_history:
            serializable_record = {
                'time': record['time'],
                'p_dg': float(record['p_dg']),
                'p_ch': float(record['p_ch']),
                'p_dis': float(record['p_dis']),
                'soc': float(record['soc']),
                'action': record['action'].tolist() if hasattr(record['action'], 'tolist') else record['action']
            }
            serializable_history.append(serializable_record)
        
        with open(filepath, 'w') as f:
            json.dump(serializable_history, f, indent=2)
        
        print(f"运行历史已保存: {filepath}")


def create_integrated_system(
    ppo_model_path: str = "models/scheme2/best/best_model.zip",
    lstm_model_path: Optional[str] = None,
    weather_data_path: str = "zhangjiakou_hourly_meteorological_data_2023.xlsx"
) -> IntegratedMicrogridSystem:
    """
    创建集成系统的工厂函数
    
    Args:
        ppo_model_path: PPO模型路径
        lstm_model_path: LSTM模型路径
        weather_data_path: 气象数据路径
        
    Returns:
        system: 集成系统实例
    """
    config = SystemConfig(
        ppo_model_path=ppo_model_path,
        lstm_model_path=lstm_model_path,
        weather_data_path=weather_data_path
    )
    
    return IntegratedMicrogridSystem(config)
