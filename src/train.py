import pandas as pd
import numpy as np
import xgboost as xgb
import mlflow
import mlflow.xgboost
import os
from sklearn.metrics import mean_squared_error, mean_absolute_error

def train():
    os.makedirs("saved_models", exist_ok=True)
    
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    
    features = ["item_id", "lag_1", "lag_7", "rolling_mean_7", "dow", "month"]
    target = "sales"
    
    X_train, y_train = train_df[features], train_df[target]
    X_test, y_test = test_df[features], test_df[target]
    
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Retail_Demand_Forecasting")
    
    with mlflow.start_run():
        params = {
            "n_estimators": 100,
            "max_depth": 3,
            "learning_rate": 0.1,
            "random_state": 42
        }
        
        mlflow.log_params(params)
        
        model = xgb.XGBRegressor(**params)
        model.fit(X_train, y_train)
        
        preds = model.predict(X_test)
        
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)

        # Baseline: predict the average of the previous 7 days
        baseline_mae = mean_absolute_error(y_test, X_test["rolling_mean_7"])
        mlflow.log_metric("baseline_mae", baseline_mae)
        print(f"Baseline MAE: {baseline_mae:.4f}")
        
        mlflow.xgboost.log_model(model, "model")
        
        # Save model locally
        model.save_model("saved_models/xgboost_model.json")
        print(f"Model trained! RMSE: {rmse:.4f}, MAE: {mae:.4f}")

if __name__ == "__main__":
    train()