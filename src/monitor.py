import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

def monitor():
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    
    features = ["item_id", "lag_1", "lag_7", "rolling_mean_7"]
    
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=train_df[features], current_data=test_df[features])
    
    report.save_html("data_drift_report.html")
    print("Data drift report generated at data_drift_report.html")

if __name__ == "__main__":
    monitor()