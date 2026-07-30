import pandas as pd
from sklearn.preprocessing import MinMaxScaler


file_path = r"C:\Users\apple pc\Desktop\10066_cybersecurity_attacks.xlsx"


df = pd.read_excel(file_path, sheet_name='NEW')


scaler = MinMaxScaler()
numeric_columns = df.select_dtypes(include=['float64', 'int64']).columns
df[numeric_columns] = scaler.fit_transform(df[numeric_columns])

print("Normalized Data:")
print(df)
