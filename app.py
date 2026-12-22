from flask import Flask, request, jsonify
import xgboost as xgb
import pandas as pd
import os

app = Flask(__name__)

# Load model
model = xgb.XGBRegressor()
model_path = os.path.join("saved_models", "xgboost_model.json")
if os.path.exists(model_path):
    model.load_model(model_path)
else:
    print(f"Warning: Model not found at {model_path}")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        features = ["item_id", "lag_1", "lag_7", "rolling_mean_7", "dow", "month"]
        
        # create a dataframe from single input or batch
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        else:
            df = pd.DataFrame(data)
            
        df = df[features]
        predictions = model.predict(df)
        
        return jsonify({"predictions": predictions.tolist()})
        
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001)