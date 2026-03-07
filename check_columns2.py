import pandas as pd
df = pd.read_excel('张家口算例(1).xlsx')
print("Columns:", df.columns.tolist())
print("\nShape:", df.shape)
print("\nFirst few rows:")
print(df.head())
