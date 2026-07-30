# -*- coding: utf-8 -*-
"""
Created on Tue Apr  7 13:40:54 2026

@author: apple pc
"""

# -*- coding: utf-8 -*-
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ===================== Load Data =====================
file_path = r"C:\Users\apple pc\Desktop\data.xlsx"
df = pd.read_excel(file_path, sheet_name='Sheet1')

# فرض: ستون هدف 'target' است و بقیه ویژگی‌ها ورودی
X = df.drop(columns=['target'])
y = df['target']

# ===================== Split Data =====================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===================== Initialize CATR =====================
model = CatBoostRegressor(
    iterations=1000,
    learning_rate=0.05,
    depth=6,
    loss_function='RMSE',
    random_seed=42,
    verbose=100
)

# ===================== Train =====================
model.fit(X_train, y_train, eval_set=(X_test, y_test))

# ===================== Predict =====================
y_pred = model.predict(X_test)

# ===================== Metrics =====================
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"R2 Score: {r2:.4f}")
print(f"MSE: {mse:.4f}")
print(f"MAE: {mae:.4f}")