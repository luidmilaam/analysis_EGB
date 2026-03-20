import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler

# === 2️⃣ Загружаем очищенные данные ===
df = pd.read_csv("processed_loan_data.csv")

# === 3️⃣ Добавляем новые признаки ===

# ➤ Loan-to-Income Ratio (Отношение суммы кредита к доходу)
df["loan_income_ratio"] = df["loan_amnt"] / (df["annual_inc"] + 1)

# ➤ Credit Usage Ratio (Использование кредитного лимита)
df["credit_usage_ratio"] = df["revol_bal"] / (df["total_acc"] + 1)

# ➤ Employment Length (Числовое преобразование)
df["emp_length"] = df["emp_length"].astype(str).str.extract(r"(\d+)").astype(float)

# ➤ Payment-to-Income Ratio (Размер платежа в процентах от дохода)
df["payment_income_ratio"] = df["installment"] / (df["annual_inc"] + 1)

# ➤ Term Length in Years (Срок кредита в годах)
df["term_years"] = df["term"].str.extract(r"(\d+)").astype(float) / 12  # Конвертируем в годы

# ➤ Преобразование loan_status в числовой формат (если не бинарные 0/1)
if df["loan_status"].dtype == "object":
    df["loan_status"] = df["loan_status"].map({"Fully Paid": 1, "Charged Off": 0})  # Можно поменять на другие категории
    df = df.dropna(subset=["loan_status"])  # Удаляем строки, если статус не соответствует известным значениям

# ➤ Логарифмируем для сглаживания распределений
df["loan_income_ratio"] = np.log1p(df["loan_income_ratio"])
df["credit_usage_ratio"] = np.log1p(df["credit_usage_ratio"])
df["log_payment_income_ratio"] = np.log1p(df["payment_income_ratio"])

# ➤ Удаляем выбросы (top 1% значений)
loan_income_threshold = df["loan_income_ratio"].quantile(0.99)
credit_usage_threshold = df["credit_usage_ratio"].quantile(0.99)
payment_income_threshold = df["log_payment_income_ratio"].quantile(0.99)

df = df[
    (df["loan_income_ratio"] < loan_income_threshold) &
    (df["credit_usage_ratio"] < credit_usage_threshold) &
    (df["log_payment_income_ratio"] < payment_income_threshold)
]

# ➤ Пересчитываем корреляции с loan_status
correlations = df.corr(numeric_only=True)["loan_status"].sort_values(ascending=False)
print("Корреляции с loan_status:\n", correlations)

# === 4️⃣ Масштабируем количественные признаки ===
scaler = MinMaxScaler()
df[["loan_income_ratio", "credit_usage_ratio", "log_payment_income_ratio", "term_years"]] = scaler.fit_transform(
    df[["loan_income_ratio", "credit_usage_ratio", "log_payment_income_ratio", "term_years"]]
)

# === 5️⃣ Визуализация распределения новых признаков ===
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Loan-to-Income Ratio
axes[0, 0].hist(df["loan_income_ratio"], bins=50, color="blue", alpha=0.7)
axes[0, 0].set_title("Loan-to-Income Ratio Distribution")
axes[0, 0].set_xlabel("Loan-to-Income Ratio")
axes[0, 0].set_ylabel("Frequency")

# Credit Usage Ratio
axes[0, 1].hist(df["credit_usage_ratio"], bins=50, color="green", alpha=0.7)
axes[0, 1].set_title("Credit Usage Ratio Distribution")
axes[0, 1].set_xlabel("Credit Usage Ratio")
axes[0, 1].set_ylabel("Frequency")

# Payment-to-Income Ratio
axes[1, 0].hist(df["payment_income_ratio"], bins=50, color="purple", alpha=0.7)
axes[1, 0].set_title("Payment-to-Income Ratio Distribution")
axes[1, 0].set_xlabel("Payment-to-Income Ratio")
axes[1, 0].set_ylabel("Frequency")

# Term Length (Years)
axes[1, 1].hist(df["term_years"], bins=20, color="orange", alpha=0.7)
axes[1, 1].set_title("Term Length (Years) Distribution")
axes[1, 1].set_xlabel("Term Length (Years)")
axes[1, 1].set_ylabel("Frequency")

plt.tight_layout()
plt.show()

# ➤ Визуализация логарифмированного Payment-to-Income Ratio
plt.figure(figsize=(10, 4))
sns.histplot(df["log_payment_income_ratio"], bins=50, color="purple", kde=True)
plt.xlabel("Log Payment-to-Income Ratio")
plt.ylabel("Frequency")
plt.title("Log Payment-to-Income Ratio Distribution")
plt.show()

# === 6️⃣ Сохраняем обновленные данные ===
df.to_csv("processed_loan_data_updated.csv", index=False)

print("✅ Новые признаки добавлены и сохранены в 'processed_loan_data_updated.csv'")
print(df.columns)

