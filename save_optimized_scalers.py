"""
保存优化模型的归一化器
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from lstm_climate_predictor.data_processor import ClimateDataProcessor
import joblib

# 重新处理数据并保存归一化器
data_path = 'zhangjiakou_hourly_meteorological_data_2023.xlsx'

processor = ClimateDataProcessor(
    file_path=data_path,
    sequence_length=24,
    prediction_horizon=24
)

# 处理数据
processed_data = processor.process_pipeline(batch_size=64)

# 保存归一化器到优化模型目录
scaler_path = './climate_models/lstm_optimized_20260304_020433/scalers.pkl'
processor.save_scalers(scaler_path)

print(f"归一化器已保存到: {scaler_path}")
