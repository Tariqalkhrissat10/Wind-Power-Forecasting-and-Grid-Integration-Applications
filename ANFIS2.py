import pandas as pd
from sklearn.model_selection import train_test_split
#import lightgbm as lgb
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
from sklearn.svm import SVR
from xgboost import XGBRegressor

file_path = r'C:\Users\apple pc\Desktop\Book2.csv'
df = pd.read_csv(file_path)


print("Columns in the CSV file:", df.columns)


required_columns = ["Nstory", "Baylen", "StoryHight_Ratio", "Nbay", "FloorDL", "RoofDL", "T1"]
missing_columns = [col for col in required_columns if col not in df.columns]


if missing_columns:
    print(f"The following columns are missing in the CSV file: {missing_columns}")
else:
    
    X = df[required_columns]
    if "a" in df.columns: 
        y = df["a"]

       
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

      
        print(f"Number of training samples: {len(X_train)}")
        print(f"Number of testing samples: {len(X_test)}")

     
        xgb_model = XGBRegressor()
        xgb_model.fit(X_train, y_train)

        
        y_pred_test = xgb_model.predict(X_test)
        y_pred_train = xgb_model.predict(X_train)
    
    
        preds_all = [y_pred_train , y_pred_test]
        
        print("Test Predictions:", y_pred_test[:10])  
        print("Test Actual Values:", y_test[:10].values)  
        print("Train Predictions:", y_pred_train[:10]) 
        print("Train Actual Values:", y_train[:10].values)  

        
        mse_test = mean_squared_error(y_test, y_pred_test)
        rmse_test = np.sqrt(mse_test)
        r2_test = r2_score(y_test, y_pred_test)

        mse_train = mean_squared_error(y_train, y_pred_train)
        rmse_train = np.sqrt(mse_train)
        r2_train = r2_score(y_train, y_pred_train)

       
        print(f"Test Root Mean Squared Error (RMSE): {rmse_test}")
        print(f"Test R^2 Score: {r2_test}")
        print(f"Train Root Mean Squared Error (RMSE): {rmse_train}")
        print(f"Train R^2 Score: {r2_train}")
       # "Overall R^2 Score": r2_score(y, y_pred_all)
       
        df["predicted_column"] = xgb_model.predict(X)

       
        new_data = pd.DataFrame({
            "Nstory": [3],
            "Baylen": [2.5],
            "StoryHight_Ratio": [1.2],
            "Nbay": [4],
            "FloorDL": [5.6],
            "RoofDL": [2.3],
            "T1": [0.75]
        })
        predicted_value = xgb_model.predict(new_data)[0]
        print(f"Predicted target value for the new data: {predicted_value}")
    else:
        print("The column 'a' is not available in the CSV file.")
