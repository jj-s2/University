"""
集成微电网系统核心 - 对齐PDF建模版本
整合LSTM气候预测器和对齐PDF建模的PPO调度模型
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
from environments.microgrid_env_aligned import MicroGridEnvAligned
from data.data_generator import MicroGridDataGenerator
from lstm_climate_predictor.predictor import ClimatePredictor


@dataclass
class SystemConfig:
    """系统配置 - 对齐PDF建模"""
    # PPO模型配置
    ppo_model_path: str = "models/aligned/ppo_aligned_20260306_125546/best_model.zip"
    
    # LSTM模型配置
    lstm_model_path: Optional[str] = None
    lstm_scaler_path: Optional[str] = None
    
    # 环境参数 - 匹配张家口算例数据规模
    wt_max: float = 15.0       # 风电最大出力 MW
    pv_max: float = 10.0       # 光伏最大出力 MW
    load_max: float = 25.0     # 负荷最大 MW
    sell_price: float = 0.372  # 售电价格 元/kWh
    
    # 储能参数 - 对齐PDF建模
    soc_min: float = 0.2
    soc_max: float = 0.8
    soc_init: float = 0.5
    capacity: float = 10.0     # 储能容量 MWh
    
    # 柴油机参数 - 对齐PDF建模
    dg_min: float = 2.0        # 最小出力 MW
    dg_max: float = 10.0       # 最大出力 MW
    
    # 预测参数
    sequence_length: int = 24
    prediction_horizon: int = 24
    
    # 数据路径
    weather_data_path: str = "zhangjiakou_hourly_meteorological_data_2023.xlsx"
    schedule_data_path: str = "张家口算例(1).xlsx"


class IntegratedMicrogridSystemAligned:
    """
    集成微电网系统 - 对齐PDF建模版本
    
    功能:
    - 加载LSTM气候预测模型
    - 加载对齐PDF建模的PPO调度模型
    - 实时气候预测
    - 微电网调度决策（支持启停状态、主动电网交互）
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
        self.env: Optional[MicroGridEnvAligned] = None
        
        # 状态
        self.current_time: int = 0
        self.current_soc: float = self.config.soc_init
        self.prev_dg_power: float = self.config.dg_min
        self.u_DG_prev: int = 1  # 上一时刻启停状态
        self.historical_weather: Optional[pd.DataFrame] = None
        self.current_predictions: Optional[Dict] = None
        
        # 历史记录
        self.operation_history: List[Dict] = []
        
        # 初始化
        self._initialize()
    
    def _initialize(self):
        """初始化系统组件"""
        print(f"\n{'='*70}")
        print("初始化集成微电网系统 - 对齐PDF建模")
        print(f"{'='*70}")
        
        # 1. 加载LSTM气候预测器
        self._load_climate_predictor()
        
        # 2. 加载PPO模型
        self._load_ppo_model()
        
        # 3. 创建环境
        self._create_environment()
        
        print(f"{'='*70}\n")
    
    def _load_climate_predictor(self):
        """加载LSTM气候预测器"""
        print("\n[1/3] 加载LSTM气候预测器...")
        
        try:
            # 查找最新的LSTM模型
            import glob
            model_dirs = glob.glob("climate_models/lstm_optimized_*")
            
            if model_dirs:
                latest_model_dir = max(model_dirs, key=os.path.getmtime)
                model_path = os.path.join(latest_model_dir, "best_model.pth")
                scaler_path = os.path.join(latest_model_dir, "scalers.pkl")
                
                if os.path.exists(model_path) and os.path.exists(scaler_path):
                    self.climate_predictor = ClimatePredictor(
                        model_path=model_path,
                        scaler_path=scaler_path,
                        device='cpu'
                    )
                    print(f"  ✓ LSTM预测器加载成功")
                    print(f"    模型路径: {model_path}")
                else:
                    print(f"  ⚠ 模型文件不存在，将使用默认数据")
                    self.climate_predictor = None
            else:
                print(f"  ⚠ 未找到LSTM模型目录，将使用默认数据")
                self.climate_predictor = None
                
        except Exception as e:
            print(f"  ✗ LSTM预测器加载失败: {e}")
            self.climate_predictor = None
    
    def _load_ppo_model(self):
        """加载PPO模型"""
        print("\n[2/3] 加载PPO调度模型...")
        
        try:
            if os.path.exists(self.config.ppo_model_path):
                self.ppo_model = PPO.load(self.config.ppo_model_path)
                print(f"  ✓ PPO模型加载成功")
                print(f"    模型路径: {self.config.ppo_model_path}")
            else:
                print(f"  ✗ 模型文件不存在: {self.config.ppo_model_path}")
                raise FileNotFoundError(f"PPO模型未找到: {self.config.ppo_model_path}")
                
        except Exception as e:
            print(f"  ✗ PPO模型加载失败: {e}")
            raise
    
    def _create_environment(self):
        """创建微电网环境"""
        print("\n[3/3] 创建微电网环境...")
        
        try:
            # 从张家口算例数据创建数据生成器
            import pandas as pd
            df = pd.read_excel(self.config.schedule_data_path, header=1)
            
            wt = df['WT_MW'].values
            pv = df['PV_MW'].values
            load = df['Load_MW'].values
            buy_price = df['Buy_Price (元/kWh)'].values
            
            # 临时保存处理后的数据
            processed_df = pd.DataFrame({
                'WT': wt,
                'PV': pv,
                'Load': load,
                'Buy_Price': buy_price
            })
            temp_path = 'temp_schedule_data.xlsx'
            processed_df.to_excel(temp_path, index=False)
            
            data_generator = MicroGridDataGenerator(temp_path)
            
            # 创建环境
            self.env = MicroGridEnvAligned(
                data_generator=data_generator,
                wt_max=self.config.wt_max,
                pv_max=self.config.pv_max,
                load_max=self.config.load_max,
                sell_price=self.config.sell_price,
                w1=0.5,
                w2=0.5,
                reward_scale=0.000001
            )
            
            print(f"  ✓ 环境创建成功")
            print(f"    风电最大: {self.config.wt_max} MW")
            print(f"    光伏最大: {self.config.pv_max} MW")
            print(f"    负荷最大: {self.config.load_max} MW")
            print(f"    储能容量: {self.config.capacity} MWh")
            print(f"    柴油机范围: [{self.config.dg_min}, {self.config.dg_max}] MW")
            
        except Exception as e:
            print(f"  ✗ 环境创建失败: {e}")
            raise
    
    def predict_climate(self, historical_data: pd.DataFrame) -> pd.DataFrame:
        """
        预测未来气候条件
        
        Args:
            historical_data: 历史气象数据
            
        Returns:
            未来24小时预测结果
        """
        if self.climate_predictor is None:
            print("⚠ LSTM预测器未加载，使用默认预测")
            # 返回默认预测
            return pd.DataFrame({
                'WindSpeed_100m_m_s': [5.0] * 24,
                'GHI_Wh_m2': [500.0] * 24,
                'Temperature_2m_C': [20.0] * 24
            })
        
        try:
            predictions = self.climate_predictor.predict_from_dataframe(historical_data)
            return predictions
        except Exception as e:
            print(f"⚠ 气候预测失败: {e}")
            return pd.DataFrame({
                'WindSpeed_100m_m_s': [5.0] * 24,
                'GHI_Wh_m2': [500.0] * 24,
                'Temperature_2m_C': [20.0] * 24
            })
    
    def get_observation(self) -> np.ndarray:
        """
        获取当前观测向量
        
        Returns:
            78维观测向量
        """
        if self.climate_predictor is not None:
            # 使用LSTM预测生成观测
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
        
        # 回退：使用环境默认观测
        if self.env is not None:
            obs, _ = self.env.reset()
            return obs
        
        return np.zeros(78, dtype=np.float32)
    
    def get_scheduling_action(self, observation: np.ndarray) -> np.ndarray:
        """
        获取调度动作
        
        Args:
            observation: 观测向量
            
        Returns:
            调度动作
        """
        if self.ppo_model is None:
            raise RuntimeError("PPO模型未加载")
        
        action, _ = self.ppo_model.predict(observation, deterministic=True)
        return action
    
    def step(self, action: np.ndarray) -> Dict:
        """
        执行一步调度
        
        Args:
            action: 调度动作 [u_DG, P_DG_ratio, P_ESS, P_grid]
            
        Returns:
            执行结果
        """
        if self.env is None:
            raise RuntimeError("环境未创建")
        
        # 执行动作
        obs, reward, done, truncated, info = self.env.step(action)
        
        # 更新状态
        self.current_time = self.env.t
        self.current_soc = self.env.SOC
        self.prev_dg_power = info.get('P_DG', self.config.dg_min)
        self.u_DG_prev = info.get('u_DG', 1)
        
        # 记录历史
        self.operation_history.append({
            'time': self.current_time,
            'action': action.tolist(),
            'reward': reward,
            'info': info
        })
        
        return {
            'observation': obs,
            'reward': reward,
            'done': done,
            'info': info
        }
    
    def run_simulation(self, start_time: int = 0) -> pd.DataFrame:
        """
        运行24小时仿真
        
        Args:
            start_time: 开始时间
            
        Returns:
            调度结果DataFrame
        """
        print(f"\n{'='*70}")
        print("运行24小时调度仿真 - 对齐PDF建模")
        print(f"{'='*70}\n")
        
        # 重置环境
        obs, info = self.env.reset()
        self.current_time = 0
        self.current_soc = self.config.soc_init
        self.prev_dg_power = self.config.dg_min
        self.u_DG_prev = 1
        self.operation_history = []
        
        # 记录结果
        results = []
        
        for hour in range(24):
            print(f"  时段 {hour:02d}:00 ...", end='\r')
            
            # 获取调度动作
            action = self.get_scheduling_action(obs)
            
            # 执行动作
            result = self.step(action)
            info = result['info']
            
            # 记录结果
            results.append({
                'hour': hour,
                'datetime': (datetime.now() + timedelta(hours=hour)).strftime('%Y-%m-%d %H:%M:%S'),
                'time_str': f"{hour:02d}:00",
                'u_DG': info.get('u_DG', 1),
                'P_DG': info.get('P_DG', 0),
                'P_ch': info.get('P_ch', 0),
                'P_dis': info.get('P_dis', 0),
                'P_Grid_in': info.get('P_Grid_in', 0),
                'P_Grid_out': info.get('P_Grid_out', 0),
                'P_curt': info.get('P_curt', 0),
                'SOC': info.get('SOC', self.config.soc_init),
                'WT': info.get('WT', 0),
                'PV': info.get('PV', 0),
                'Load': info.get('Load', 0),
                'DG_cost': info.get('DG_cost', 0),
                'ESS_cost': info.get('ESS_cost', 0),
                'grid_cost': info.get('grid_cost', 0),
                'env_cost': info.get('env_cost', 0),
                'total_cost': info.get('total_cost', 0),
                'reward': result['reward']
            })
            
            obs = result['observation']
            
            if result['done']:
                break
        
        print(f"\n  ✓ 仿真完成！")
        
        # 创建DataFrame
        df = pd.DataFrame(results)
        
        # 计算统计信息
        total_cost = df['total_cost'].sum()
        total_renewable = df['WT'].sum() + df['PV'].sum()
        total_load = df['Load'].sum()
        
        print(f"\n{'='*70}")
        print("仿真结果统计")
        print(f"{'='*70}")
        print(f"  总成本: {total_cost:.2f} 元")
        print(f"  可再生能源发电: {total_renewable:.2f} MWh")
        print(f"  总负荷: {total_load:.2f} MWh")
        print(f"  可再生能源占比: {total_renewable/total_load*100:.1f}%")
        print(f"{'='*70}\n")
        
        return df
    
    def save_results(self, df: pd.DataFrame, output_path: str = None):
        """
        保存调度结果
        
        Args:
            df: 调度结果DataFrame
            output_path: 输出路径
        """
        if output_path is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_path = f"schedule_aligned_{timestamp}.csv"
        
        df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"✓ 调度结果已保存: {output_path}")


if __name__ == '__main__':
    # 测试系统
    config = SystemConfig()
    system = IntegratedMicrogridSystemAligned(config)
    
    # 运行仿真
    results = system.run_simulation()
    
    # 保存结果
    system.save_results(results)
