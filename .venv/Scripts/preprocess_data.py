import pandas as pd
import numpy as np

# Загружаем оба файла
df_2014_18 = pd.read_csv("C:/Users/luidm/Downloads/loan_2014_18.csv", low_memory=False)
df_2019_20 = pd.read_csv("C:/Users/luidm/Downloads/loan_2019_20.csv", low_memory=False)

# Объединяем данные
df = pd.concat([df_2014_18, df_2019_20], ignore_index=True)

# Выбираем важные колонки
important_columns = [
    "loan_amnt", "term", "int_rate", "installment",
    "annual_inc", "dti", "home_ownership", "emp_length",
    "fico_range_low", "fico_range_high", "inq_last_6mths",
    "open_acc", "revol_bal", "total_acc",
    "loan_status", "recoveries", "collections_12_mths_ex_med",
    "pub_rec_bankruptcies", "debt_settlement_flag"
]

df_filtered = df[important_columns]

# 1️⃣ Удаляем выбросы (top 1% доходов)
income_threshold = df_filtered["annual_inc"].quantile(0.99)
df_filtered = df_filtered[df_filtered["annual_inc"] < income_threshold]

# 2️⃣ Применяем логарифм к annual_inc
df_filtered["annual_inc"] = np.log(df_filtered["annual_inc"] + 1)

# 3️⃣ One-hot encoding для home_ownership
df_filtered = pd.get_dummies(df_filtered, columns=["home_ownership"], drop_first=True)

# Проверяем, что теперь нужные колонки есть
print("Колонки после one-hot encoding:", df_filtered.columns)

# 4️⃣ Сохраняем обработанные данные
df_filtered.to_csv("processed_loan_data.csv", index=False)

print("✅ Данные за 2014-2020 обработаны и сохранены в 'processed_loan_data.csv'")