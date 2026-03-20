import pandas as pd

df_2014_18 = pd.read_csv("C:/Users/luidm/Downloads/loan_2014_18.csv", low_memory=False)
print(df_2014_18.info())  # Информация о колонках
print(df_2014_18.head())  # Первые строки
df_2019 = pd.read_csv("C:/Users/luidm/Downloads/loan_2019_20.csv", low_memory=False)
print(df_2019.info())
