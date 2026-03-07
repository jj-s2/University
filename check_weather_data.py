import pandas as pd
import numpy as np

# 读取气象数据
df = pd.read_excel('zhangjiakou_hourly_meteorological_data_2023.xlsx')

print('='*60)
print('张家口2023年小时气象数据分析')
print('='*60)

print('\n数据形状:', df.shape)
print('\n列名:', df.columns.tolist())
print('\n前10行数据:')
print(df.head(10))

print('\n数据类型:')
print(df.dtypes)

print('\n基本统计信息:')
print(df.describe())

print('\n缺失值统计:')
print(df.isnull().sum())

# 检查是否有日期时间列
datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
print('\n日期时间列:', datetime_cols)

# 保存列信息供后续使用
with open('weather_columns_info.txt', 'w', encoding='utf-8') as f:
    f.write(f"数据形状: {df.shape}\n")
    f.write(f"列名: {df.columns.tolist()}\n")
    f.write(f"\n数据类型:\n{df.dtypes}\n")
    f.write(f"\n基本统计:\n{df.describe()}\n")

print('\n分析完成，信息已保存到 weather_columns_info.txt')
