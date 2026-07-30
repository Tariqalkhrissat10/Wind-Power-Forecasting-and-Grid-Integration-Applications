import pandas as pd
from sklearn.feature_selection import SelectKBest, f_regression

# 1. خواندن داده از فایل اکسل
df = pd.read_excel(r'C:\Users\apple pc\Desktop\60.renewable_hydrogen_dataset_2535.xlsx',
                   sheet_name='LOF')

target_column = 'System_Efficiency_%'

# حذف ردیف‌هایی که هدف یا هر ویژگی NaN دارد
df = df.dropna(subset=[target_column])  # حذف NaN هدف

# جدا کردن ویژگی‌ها و هدف
X = df.drop(columns=[target_column])
y = df[target_column]

# اگر در X هم NaN هست حذفش یا پر کن (مثلا حذف ردیف‌ها)
X = X.dropna()

# برای اطمینان، اندیس‌ها رو هم هماهنگ کن
y = y.loc[X.index]

print("کل ویژگی‌ها:")
print(X.columns.tolist())

# انتخاب 5 ویژگی برتر با معیار F-statistic برای رگرسیون
k_features = 5
selector = SelectKBest(score_func=f_regression, k=k_features)

X_selected = selector.fit_transform(X, y)

mask = selector.get_support()
selected_features = X.columns[mask]

print(f"\n{ k_features } ویژگی برتر انتخاب شده بر اساس F-static (رگرسیون):")
for feat in selected_features:
    print(feat)

scores = selector.scores_
feature_scores = pd.DataFrame({'Feature': X.columns, 'F-Score': scores})
print("\nنمره F هر ویژگی:")
print(feature_scores.sort_values(by='F-Score', ascending=False))
