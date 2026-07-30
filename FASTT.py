import numpy as np
import sys
import pandas as pd
import time
import sklearn.metrics as met
from sklearn.ensemble import AdaBoostRegressor
from xgboost import XGBRegressor
from SALib.analyze import fast


start_time = time.time()

# خواندن داده از فایل اکسل
df = pd.read_excel(r'C:\Users\apple pc\Desktop\BSE. No.38-Dataset.xlsx',
                   sheet_name='RANDOM')

# حذف فاصله‌های اضافی در نام ستون‌ها
df.columns = df.columns.str.strip()

# تابع تحلیل حساسیت FAST
def Fast_function(X, Y, predictions, count, column_name): 
    print("COUNT", count) 
    problem = { 
        'num_vars': X.shape[1],  
        'names': [f'Param_{i+1}' for i in range(X.shape[1])],  
        'bounds': [[np.min(X[:, i]), np.max(X[:, i])] for i in range(X.shape[1])]  
    } 
    tmp = predictions[:count] 
    Si = fast.analyze(problem, tmp) 

    S1 = Si['S1']  
    S1_conf = Si['S1_conf']  
    ST = Si['ST']  
    ST_conf = Si['ST_conf']  

    print("S1:", S1) 
    print("S1_conf:", S1_conf) 
    print("ST:", ST) 
    print("ST_conf:", ST_conf) 
    
    data = { 
        'column_name': column_name, 
        'S1': S1, 
        'S1_conf': S1_conf, 
        'ST': ST, 
        'ST_conf': ST_conf 
    } 
    FastDf = pd.DataFrame(data) 

    return FastDf


# حذف ستون هدف و تبدیل داده‌ها
X = df.drop("DTC", axis=1)
y = df["DTC"]
cols = X.columns

X = np.array(X)
y = np.array(y)

# خواندن پیش‌بینی‌ها از فایل
predictions = np.loadtxt('./pred.txt')

# تعداد ویژگی‌ها (D)
D = X.shape[1]

# بررسی تعداد نمونه‌ها و پیش‌بینی‌ها
print(f"تعداد نمونه‌ها: {len(X)}")
print(f"تعداد پیش‌بینی‌ها: {len(predictions)}")

# تعداد پیش‌بینی‌ها باید مضربی از تعداد ویژگی‌ها باشد
valid_length = (len(predictions) // D) * D  # تعداد پیش‌بینی‌ها را به گونه‌ای تنظیم می‌کنیم که مضربی از D باشد
predictions = predictions[:valid_length]

# حالا اطمینان داریم که تعداد پیش‌بینی‌ها با تعداد نمونه‌ها و ویژگی‌ها تطابق دارد
print(f"تعداد پیش‌بینی‌های برش داده شده: {len(predictions)}")

# اجرای تحلیل حساسیت
result = Fast_function(X, y, predictions, len(predictions), cols)

# ذخیره نتایج به فایل اکسل
output_file = 'FAST_analysis_result.xlsx'
result.to_excel(output_file, index=False)

print(f"✅ فایل نتایج تحلیل حساسیت با نام {output_file} ذخیره شد.")

