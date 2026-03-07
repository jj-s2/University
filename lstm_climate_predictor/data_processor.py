"""
气象数据预处理模块 - 推理版本
用于特征工程和为LSTM模型准备输入数据
"""

import pandas as pd
import numpy as np
from typing import List, Optional
from sklearn.preprocessing import StandardScaler
import joblib


class ClimateDataProcessor:
    """
    气象数据预处理器 - 推理版本
    
    处理流程:
    1. 加载原始气象数据
    2. 特征工程（提取时间特征、计算衍生特征）
    3. 应用归一化
    4. 创建序列数据（用于LSTM）
    """
    
    # 核心气象特征（用于预测）
    CORE_FEATURES = [
        'GHI_Wh_m2',           # 全球水平辐射
        'DNI_Wh_m2',           # 直接法向辐射
        'DHI_Wh_m2',           # 散射水平辐射
        'Temperature_2m_C',    # 2米温度
        'WindSpeed_10m_m_s',   # 10米风速
        'WindSpeed_50m_m_s',   # 50米风速
        'WindSpeed_100m_m_s',  # 100米风速
        'WindDirection_10m_deg', # 风向
        'RelativeHumidity_2m_pct', # 相对湿度
        'SurfacePressure_kPa', # 地表气压
    ]
    
    # 时间特征
    TIME_FEATURES = [
        'hour_sin', 'hour_cos',
        'day_of_year_sin', 'day_of_year_cos',
        'month_sin', 'month_cos'
    ]
    
    # 衍生特征
    DERIVED_FEATURES = [
        'Total_Irradiance', 
        'Temp_Dewpoint_Diff', 
        'WindSpeed_Ratio_50_10', 
        'WindSpeed_Ratio_100_50'
    ]
    
    def __init__(self, sequence_length: int = 24):
        """
        初始化数据处理器
        
        Args:
            sequence_length: 输入序列长度（历史小时数）
        """
        self.sequence_length = sequence_length
        self.feature_scaler: Optional[StandardScaler] = None
        self.target_scaler: Optional[StandardScaler] = None
        self.feature_columns: Optional[List[str]] = None
        self.target_columns: Optional[List[str]] = None
        
    def load_scalers(self, scaler_path: str):
        """
        加载归一化器
        
        Args:
            scaler_path: 归一化器保存路径
        """
        data = joblib.load(scaler_path)
        self.feature_scaler = data['feature_scaler']
        self.target_scaler = data['target_scaler']
        self.feature_columns = data['feature_columns']
        self.target_columns = data['target_columns']
        print(f"归一化器已加载: {scaler_path}")
        
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        特征工程
        - 提取时间特征（周期性编码）
        - 计算衍生特征
        
        Args:
            df: 输入数据框
            
        Returns:
            特征工程后的数据框
        """
        df = df.copy()
        
        # 时间周期性编码
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        
        # 一年中的第几天
        if 'datetime' in df.columns:
            df['day_of_year'] = df['datetime'].dt.dayofyear
        else:
            df['day_of_year'] = df['month'] * 30 + df['day']
        
        df['day_of_year_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
        df['day_of_year_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)
        
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        # 计算衍生特征
        # 总辐射量
        df['Total_Irradiance'] = df['GHI_Wh_m2'] + df['DNI_Wh_m2'] + df['DHI_Wh_m2']
        
        # 温度露点差（湿度指标）
        if 'Dewpoint_2m_C' in df.columns:
            df['Temp_Dewpoint_Diff'] = df['Temperature_2m_C'] - df['Dewpoint_2m_C']
        else:
            df['Temp_Dewpoint_Diff'] = 0.0
        
        # 风速比值（不同高度的风速关系）
        df['WindSpeed_Ratio_50_10'] = df['WindSpeed_50m_m_s'] / (df['WindSpeed_10m_m_s'] + 1e-6)
        df['WindSpeed_Ratio_100_50'] = df['WindSpeed_100m_m_s'] / (df['WindSpeed_50m_m_s'] + 1e-6)
        
        return df
    
    def prepare_features(self, df: pd.DataFrame) -> np.ndarray:
        """
        准备特征数据
        
        Args:
            df: 输入数据框（已进行特征工程）
            
        Returns:
            特征矩阵
        """
        # 定义特征列（输入）
        feature_cols = self.CORE_FEATURES + self.TIME_FEATURES + self.DERIVED_FEATURES
        
        # 确保所有列都存在
        available_features = [col for col in feature_cols if col in df.columns]
        
        if len(available_features) != len(feature_cols):
            missing = set(feature_cols) - set(available_features)
            raise ValueError(f"缺少特征列: {missing}")
        
        X = df[available_features].values
        
        # 归一化
        if self.feature_scaler is not None:
            X = self.feature_scaler.transform(X)
        
        return X
    
    def create_sequence(self, df: pd.DataFrame) -> np.ndarray:
        """
        创建序列数据用于LSTM
        
        Args:
            df: 输入数据框
            
        Returns:
            序列数据 (1, sequence_length, n_features)
        """
        # 特征工程
        df_processed = self.engineer_features(df)
        
        # 准备特征
        X = self.prepare_features(df_processed)
        
        # 确保数据长度足够
        if len(X) < self.sequence_length:
            raise ValueError(f"数据长度 {len(X)} 小于序列长度 {self.sequence_length}")
        
        # 取最后sequence_length个时间步
        X_seq = X[-self.sequence_length:]
        
        # 添加batch维度
        X_seq = X_seq[np.newaxis, ...]
        
        return X_seq
    
    def inverse_transform_predictions(self, predictions: np.ndarray) -> np.ndarray:
        """
        反归一化预测结果
        
        Args:
            predictions: 归一化后的预测结果
            
        Returns:
            反归一化后的预测结果
        """
        if self.target_scaler is None:
            return predictions
        
        # 重塑为2D进行反归一化
        pred_shape = predictions.shape
        pred_2d = predictions.reshape(-1, pred_shape[-1])
        predictions = self.target_scaler.inverse_transform(pred_2d)
        
        return predictions.reshape(pred_shape)
