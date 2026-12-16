import pandas as pd

df = pd.read_csv("StudentsPerformance.csv", encoding="latin-1")
print(df.head())
print(df.shape)
print(df.columns)
print(df.dtypes)
print(df.isnull().sum())