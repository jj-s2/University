import pandas as pd
df = pd.read_excel('zhangjiakou_hourly_meteorological_data_2023.xlsx')
print("Columns:", df.columns.tolist())
print("\nFirst few rows:")
print(df.head())
