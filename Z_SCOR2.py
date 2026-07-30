# -*- coding: utf-8 -*-
"""
Created on Sat Jul 19 10:59:59 2025

@author: apple pc
"""

import pandas as pd
from scipy.stats import zscore

# بارگذاری فایل اکسل
data = pd.read_excel(
     r'C:\Users\apple pc\Desktop\BSE.39.xlsx',
     sheet_name='DATA'
)

df = pd.DataFrame(data)

# انتخاب فقط ستون‌های عددی
numeric_df = df.select_dtypes(include=['float64', 'int64'])

# محاسبه Z-Score
z_scores = zscore(numeric_df)

# تبدیل به DataFrame برای هم‌ترازی با df
z_scores_df = pd.DataFrame(z_scores, columns=numeric_df.columns, index=df.index)

# تعریف آستانه برای Z-Score
upper_threshold = 3
lower_threshold = -3

# شناسایی آوتلایرها
outliers = (z_scores_df > upper_threshold) | (z_scores_df < lower_threshold)

# شمارش آوتلایرها در هر ویژگی
outlier_counts = outliers.sum(axis=0)
print("Outliers per feature:")
print(outlier_counts)

# حذف ردیف‌هایی که در هر ستون عددی آوتلایر دارند
cleaned_data = df[~outliers.any(axis=1)]

# نمایش اندازه اولیه و پس از پاک‌سازی
print(f"Original size: {df.shape}, Cleaned size: {cleaned_data.shape}")

# ذخیره فایل تمیز شده (اختیاری)
cleaned_data.to_excel(
    r'C:\Users\apple pc\Desktop\10072.cleaned_data.xlsx',
    index=False
)
print("\n✅ داده‌های پاک‌سازی‌شده ذخیره شدند.")
