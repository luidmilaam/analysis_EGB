import optuna
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score

# Загружаем обработанные данные
df = pd.read_csv("processed_loan_data_updated.csv")

# Преобразуем `emp_length` (стаж работы) в числовой формат
df["emp_length"] = df["emp_length"].astype(str).str.extract(r'(\d+)').astype(float)

# Преобразуем целевую переменную `debt_settlement_flag` в бинарный формат (0 и 1)
df["debt_settlement_flag"] = df["debt_settlement_flag"].apply(lambda x: 1 if x == "Y" else 0)

# Определяем признаки и целевую переменную
features = [
    "fico_range_low", "annual_inc", "emp_length", "dti",
    "open_acc", "revol_bal", "home_ownership_MORTGAGE",
    "home_ownership_NONE", "home_ownership_OWN", "home_ownership_RENT"
]
X = df[features]
y = df["debt_settlement_flag"]

# Разделяем данные на обучающую и тестовую выборку
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Функция для оптимизации гиперпараметров XGBoost
def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
    }

    model = XGBClassifier(**params, use_label_encoder=False, eval_metric="logloss")
    model.fit(X_train, y_train)

    # Предсказываем вероятности на тестовой выборке
    y_pred = model.predict_proba(X_test)[:, 1]

    # Вычисляем AUC-ROC
    auc = roc_auc_score(y_test, y_pred)
    return auc

# Запускаем Optuna
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=20)

# Выводим лучшие параметры
print("Лучшие параметры:", study.best_params)
print("Лучший AUC-ROC:", study.best_value)