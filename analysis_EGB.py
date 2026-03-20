import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_curve, auc

# === Загружаем и объединяем данные ===
df_all = pd.read_csv("C:/Users/luidm/PycharmProjects/loan_analysisEGB/.venv/Scripts/processed_loan_data.csv")

# === Подготавливаем данные ===
df_all["home_ownership"] = df_all["home_ownership"].fillna("OTHER")
df_all["dti"] = df_all["dti"].fillna(df_all["dti"].median())

df_all["emp_length"] = df_all["emp_length"].astype(str).str.extract(r"(\d+)").fillna(0).astype(int)

df_all["debt_settlement_flag"] = df_all["debt_settlement_flag"].astype(str).str.strip()
df_all["debt_settlement_flag"] = df_all["debt_settlement_flag"].replace(["nan", "None"], "N")
df_all["debt_settlement_flag"] = df_all["debt_settlement_flag"].apply(lambda x: 1 if x == "Y" else 0)

# === Формируем признаки и целевую переменную ===
X = df_all[["fico_range_low", "annual_inc", "emp_length", "dti", "open_acc", "revol_bal", "home_ownership"]]
y = df_all["debt_settlement_flag"].astype(int)

X = pd.get_dummies(X, columns=["home_ownership"], drop_first=True)

scaler = MinMaxScaler()
X[["annual_inc", "dti", "revol_bal"]] = scaler.fit_transform(X[["annual_inc", "dti", "revol_bal"]])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# === Обучаем XGBoost ===
model = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
model.fit(X_train, y_train)

# === Проверяем точность модели ===
accuracy = model.score(X_test, y_test)
print(f"📊 Новая точность модели: {accuracy:.2%}")

# === Визуализация важности признаков ===
features = X.columns
importances = model.feature_importances_

plt.figure(figsize=(8, 5))
plt.barh(features, importances, color="purple")
plt.xlabel("Feature Importance Score")
plt.ylabel("Features")
plt.title("Feature Importance in XGBoost Model (Updated Data)")
plt.show()

# === ROC-кривая ===
y_scores = model.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_scores)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 5))
plt.plot(fpr, tpr, color="purple", label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], color="grey", linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - XGBoost Model (Updated Data)")
plt.legend()
plt.show()
