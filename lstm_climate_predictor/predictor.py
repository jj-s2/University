"""
气候预测器 - 推理版本
用于加载训练好的LSTM模型并进行实时预测
与PPO模型集成
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
import joblib
import os

from .lstm_model import LSTMClimateModel, create_lstm_model
from .model_loader import ModelLoader, verify_model_integrity, ModelLoadError
from .data_processor import ClimateDataProcessor


class ClimatePredictor:
    """
    气候预测器
    
    功能:
    - 加载训练好的LSTM模型（带完整性校验）
    - 进行单步或多步预测
    - 将预测结果转换为PPO模型可用的格式
    - 与微电网调度系统集成
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        scaler_path: Optional[str] = None,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        verify_integrity: bool = True
    ):
        """
        初始化气候预测器
        
        Args:
            model_path: 模型检查点路径
            scaler_path: 归一化器路径
            device: 计算设备
            verify_integrity: 是否验证模型完整性
        """
        self.device = device
        self.model = None
        self.data_processor = None
        self.sequence_length = 24
        self.prediction_horizon = 24
        self.model_info = {}
        
        # 创建模型加载器
        self.model_loader = ModelLoader(device=device)
        
        # 加载模型和归一化器
        if model_path:
            self.load_model(model_path, verify_integrity=verify_integrity)
        if scaler_path:
            self.load_scalers(scaler_path)
    
    def load_model(self, model_path: str, verify_integrity: bool = True):
        """
        加载训练好的LSTM模型（带完整性校验）
        
        Args:
            model_path: 模型检查点路径
            verify_integrity: 是否验证完整性
            
        Raises:
            ModelLoadError: 模型加载失败
        """
        print(f"加载LSTM模型: {model_path}")
        
        try:
            # 使用ModelLoader加载模型
            model, config = self.model_loader.load_model(
                model_path=model_path,
                verify_integrity=verify_integrity
            )
            
            self.model = model
            self.sequence_length = config.get('sequence_length', 24)
            self.prediction_horizon = config['prediction_horizon']
            self.model_info = {
                'path': model_path,
                'config': config,
                'loaded': True
            }
            
            print(f"模型加载完成")
            print(f"  输入维度: {config['input_dim']}")
            print(f"  输出维度: {config['output_dim']}")
            print(f"  预测步长: {self.prediction_horizon}")
            
        except Exception as e:
            raise ModelLoadError(f"模型加载失败: {e}")
    
    def load_scalers(self, scaler_path: str):
        """
        加载归一化器和创建数据处理器
        
        Args:
            scaler_path: 归一化器保存路径
            
        Raises:
            ModelLoadError: 归一化器加载失败
        """
        print(f"加载归一化器: {scaler_path}")
        
        try:
            # 创建数据处理器并加载归一化器
            self.data_processor = ClimateDataProcessor(
                sequence_length=self.sequence_length
            )
            self.data_processor.load_scalers(scaler_path)
            
            print(f"归一化器加载完成")
            print(f"  特征数: {len(self.data_processor.feature_columns)}")
            print(f"  目标数: {len(self.data_processor.target_columns)}")
            
        except Exception as e:
            raise ModelLoadError(f"归一化器加载失败: {e}")
    
    def predict(
        self,
        historical_data: np.ndarray,
        return_raw: bool = False
    ) -> Dict[str, np.ndarray]:
        """
        进行气候预测
        
        Args:
            historical_data: 历史气象数据 (sequence_length, n_features)
            return_raw: 是否返回原始预测值（不归一化）
            
        Returns:
            predictions: 预测结果字典
            
        Raises:
            RuntimeError: 模型未加载
        """
        if self.model is None:
            raise RuntimeError("请先加载模型")
        
        # 确保数据形状正确
        if historical_data.ndim == 2:
            historical_data = historical_data[np.newaxis, ...]  # (1, seq_len, features)
        
        # 转换为tensor
        X = torch.FloatTensor(historical_data).to(self.device)
        
        # 预测
        self.model.eval()
        with torch.no_grad():
            predictions_scaled, attention_weights = self.model(X)
        
        predictions_scaled = predictions_scaled.cpu().numpy()
        
        # 反归一化
        if self.data_processor is not None and not return_raw:
            predictions = self.data_processor.inverse_transform_predictions(predictions_scaled)
        else:
            predictions = predictions_scaled
        
        result = {
            'predictions': predictions[0],  # (prediction_horizon, n_targets)
            'attention_weights': attention_weights.cpu().numpy() if attention_weights is not None else None
        }
        
        return result
    
    def predict_from_dataframe(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        从DataFrame进行预测
        
        Args:
            df: 包含历史气象数据的DataFrame
            
        Returns:
            predictions_df: 预测结果DataFrame
        """
        if self.data_processor is None:
            raise ValueError("请先加载归一化器")
        
        # 使用数据处理器创建序列
        X_seq = self.data_processor.create_sequence(df)
        
        # 预测
        result = self.predict(X_seq)
        predictions = result['predictions']
        
        # 创建预测结果DataFrame
        pred_df = pd.DataFrame(
            predictions,
            columns=self.data_processor.target_columns
        )
        
        # 添加时间戳（假设每小时一个预测）
        if 'datetime' in df.columns:
            last_time = pd.to_datetime(df['datetime'].iloc[-1])
            pred_times = [last_time + pd.Timedelta(hours=i+1) for i in range(self.prediction_horizon)]
            pred_df['datetime'] = pred_times
        
        return pred_df
    
    def convert_to_ppo_format(
        self,
        predictions: np.ndarray,
        wt_max: float = 0.4,
        pv_max: float = 0.5,
        load_max: float = 0.6
    ) -> Dict[str, np.ndarray]:
        """
        将气候预测结果转换为PPO模型可用的格式
        
        PPO模型需要:
        - WT_norm: 风电归一化预测 (24,)
        - PV_norm: 光伏归一化预测 (24,)
        - Load_norm: 负荷归一化预测 (24,)
        
        Args:
            predictions: LSTM预测结果 (prediction_horizon, n_targets)
            wt_max: 风电最大值（用于归一化）
            pv_max: 光伏最大值（用于归一化）
            load_max: 负荷最大值（用于归一化）
            
        Returns:
            ppo_inputs: PPO模型输入字典
        """
        if self.data_processor is None or self.data_processor.target_columns is None:
            raise ValueError("请先加载目标列信息")
        
        # 创建列名到索引的映射
        target_map = {col: i for i, col in enumerate(self.data_processor.target_columns)}
        
        # 提取相关预测
        # 风电预测（使用100m风速作为风电指标）
        if 'WindSpeed_100m_m_s' in target_map:
            wind_speed = predictions[:, target_map['WindSpeed_100m_m_s']]
            # 将风速转换为风电功率（简化模型：立方关系）
            wt_pred = np.clip((wind_speed / 15.0) ** 3, 0, 1) * wt_max
        elif 'WindSpeed_50m_m_s' in target_map:
            wind_speed = predictions[:, target_map['WindSpeed_50m_m_s']]
            wt_pred = np.clip((wind_speed / 12.0) ** 3, 0, 1) * wt_max
        else:
            wt_pred = np.zeros(self.prediction_horizon)
        
        # 光伏预测（使用GHI太阳辐射）
        if 'GHI_Wh_m2' in target_map:
            ghi = predictions[:, target_map['GHI_Wh_m2']]
            # 将GHI转换为光伏功率（线性关系，最大1000 W/m²）
            pv_pred = np.clip(ghi / 1000.0, 0, 1) * pv_max
        else:
            pv_pred = np.zeros(self.prediction_horizon)
        
        # 负荷预测（基于温度和湿度）
        # 简化模型：基础负荷 + 温度影响
        base_load = load_max * 0.6  # 基础负荷60%
        
        if 'Temperature_2m_C' in target_map:
            temperature = predictions[:, target_map['Temperature_2m_C']]
            # 温度影响：高温和低温都增加负荷
            temp_effect = np.abs(temperature - 20) / 20.0  # 偏离20度的程度
            load_pred = base_load * (1 + 0.3 * temp_effect)
        else:
            load_pred = np.full(self.prediction_horizon, base_load)
        
        # 添加随机波动（模拟真实负荷变化）
        np.random.seed(42)  # 为了可重复性
        noise = np.random.normal(0, 0.05, self.prediction_horizon)
        load_pred = load_pred * (1 + noise)
        load_pred = np.clip(load_pred, 0.2 * load_max, load_max)
        
        # 归一化
        wt_norm = wt_pred / wt_max if wt_max > 0 else np.zeros_like(wt_pred)
        pv_norm = pv_pred / pv_max if pv_max > 0 else np.zeros_like(pv_pred)
        load_norm = load_pred / load_max if load_max > 0 else np.zeros_like(load_pred)
        
        return {
            'wt': wt_pred,
            'pv': pv_pred,
            'load': load_pred,
            'wt_norm': wt_norm,
            'pv_norm': pv_norm,
            'load_norm': load_norm,
            'predictions_raw': predictions
        }
    
    def get_ppo_observation(
        self,
        current_time: int,
        current_soc: float,
        prev_dg_power: float,
        historical_weather: pd.DataFrame,
        wt_max: float = 0.4,
        pv_max: float = 0.5,
        load_max: float = 0.6,
        soc_min: float = 0.2,
        soc_max: float = 0.8,
        dg_max: float = 0.5
    ) -> np.ndarray:
        """
        生成PPO模型的完整观测向量
        
        PPO观测空间: 78维
        - 当前时刻特征: 6维 [t/24, WT_norm, PV_norm, Load_norm, SOC_norm, DG_prev_norm]
        - 未来24时刻预测: 72维 [WT_norm(24), PV_norm(24), Load_norm(24)]
        
        Args:
            current_time: 当前时刻 (0-23)
            current_soc: 当前SOC值
            prev_dg_power: 上一时刻柴油机功率
            historical_weather: 历史气象数据DataFrame
            wt_max, pv_max, load_max: 最大值用于归一化
            soc_min, soc_max: SOC范围
            dg_max: 柴油机最大功率
            
        Returns:
            observation: 78维观测向量
        """
        # 获取气候预测
        pred_df = self.predict_from_dataframe(historical_weather)
        predictions = pred_df[self.data_processor.target_columns].values
        
        # 转换为PPO格式
        ppo_data = self.convert_to_ppo_format(
            predictions, wt_max, pv_max, load_max
        )
        
        # 构建当前时刻特征 (6维)
        t_norm = current_time / 24.0
        
        # 当前时刻的预测值作为当前值
        wt_current = ppo_data['wt_norm'][0]
        pv_current = ppo_data['pv_norm'][0]
        load_current = ppo_data['load_norm'][0]
        
        soc_norm = (current_soc - soc_min) / (soc_max - soc_min)
        dg_prev_norm = prev_dg_power / dg_max
        
        current_features = np.array([
            t_norm, wt_current, pv_current, load_current, soc_norm, dg_prev_norm
        ])
        
        # 未来预测 (72维)
        future_features = np.concatenate([
            ppo_data['wt_norm'],
            ppo_data['pv_norm'],
            ppo_data['load_norm']
        ])
        
        # 组合观测向量
        observation = np.concatenate([current_features, future_features])
        
        return observation.astype(np.float32)
    
    def verify_model(self) -> Dict:
        """
        验证当前加载的模型
        
        Returns:
            verification_result: 验证结果
        """
        if not self.model_info.get('loaded', False):
            return {'valid': False, 'error': '模型未加载'}
        
        model_path = self.model_info.get('path')
        if not model_path:
            return {'valid': False, 'error': '模型路径未知'}
        
        try:
            result = verify_model_integrity(model_path)
            return result
        except Exception as e:
            return {'valid': False, 'error': str(e)}


def load_trained_predictor(
    model_dir: str = './climate_models',
    model_name: str = 'best_model.pth',
    scaler_name: str = 'scalers.pkl',
    verify_integrity: bool = True
) -> ClimatePredictor:
    """
    加载训练好的预测器
    
    Args:
        model_dir: 模型目录
        model_name: 模型文件名
        scaler_name: 归一化器文件名
        verify_integrity: 是否验证完整性
        
    Returns:
        predictor: 气候预测器实例
    """
    model_path = os.path.join(model_dir, model_name)
    scaler_path = os.path.join(model_dir, scaler_name)
    
    predictor = ClimatePredictor(
        model_path=model_path,
        scaler_path=scaler_path,
        verify_integrity=verify_integrity
    )
    
    return predictor
