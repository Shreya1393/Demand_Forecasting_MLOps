import pandas as pd
import numpy as np
import os

def generate_data():
    np.random.seed(42)
    dates = pd.date_range(start="2020-01-01", end="2022-12-31", freq="D")
    items = [1, 2, 3, 4, 5]
    
    data = []
    for item in items:
        sales = np.random.poisson(lam=20, size=len(dates)) + np.random.normal(0, 5, size=len(dates))
        sales = sales + 6 * (dates.dayofweek >= 5) + 5 * np.sin(2 * np.pi * dates.dayofyear / 365.25)
        df = pd.DataFrame({"date": dates, "item_id": item, "sales": sales})
        data.append(df)
        
    df = pd.concat(data, ignore_index=True)
    df.sort_values(by=["item_id", "date"], inplace=True)
    
    # Feature Engineering
    df["lag_1"] = df.groupby("item_id")["sales"].shift(1)
    df["lag_7"] = df.groupby("item_id")["sales"].shift(7)
    df["rolling_mean_7"] = df.groupby("item_id")["sales"].transform(lambda x: x.shift(1).rolling(window=7).mean())
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df.dropna(inplace=True)
    
    # Chronological Split
    split_date = "2022-10-01"
    train = df[df["date"] < split_date]
    test = df[df["date"] >= split_date]
    
    os.makedirs("data", exist_ok=True)
    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)
    print("Data preparation complete. Saved to data/train.csv and data/test.csv")

if __name__ == "__main__":
    generate_data()