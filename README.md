# End-to-End Retail Demand Forecasting Pipeline

## 1. Project Overview & Motivation

Let's be real the biggest headache in retail isn't just selling products; it's inventory management. Understocking leads to lost revenue, and overstocking burns capital on warehousing. I built this end-to-end forecasting pipeline to tackle that exact problem using dynamic tabular feature engineering (lagging sales, rolling windows).

**The Architectural Reality Check:** Since I wanted to build and test this quickly on a standard local setup (specifically, an Intel i3 CPU framework), I skipped heavy Deep Learning. I explicitly went with tree-based gradient boosting (XGBoost). It runs incredibly fast on a multi-core CPU, handles tabular data like a champ, and avoids the data-transfer latency you get when moving batches in and out of GPU memory. 

## 2. Tech Stack & Engineering Choices

I kept the stack lean but production-ready. Here is the 'Why' behind the tools:

*   **Python:** The obvious glue for data and ML logic.
*   **XGBoost:** Extremely CPU-efficient, highly optimized for structured time-series/tabular data.
*   **MLflow:** Used to avoid messing around with manually logging validation metrics across different runs. It tracks everything cleanly in a local SQLite DB.
*   **Evidently AI:** Essential for catching feature distribution shifts before the model starts returning garbage predictions in production. 
*   **Flask & Gunicorn:** For spinning up the lightweight inference API endpoint.
*   **Docker:** Because "it works on my machine" isn't a deployment strategy. Containerizes the Flask app for seamless hand-off.
*   *(Note on Data Versioning): Keeping datasets lightweight and reproducible natively, but easy to hook into DVC for scale.*

## 3. Project Structure

Here is how the repo is laid out. I separated the data engineering, training, and monitoring logic so it doesn't turn into spaghetti code.

```text
.
├── data/                  # Auto-generated synthetic datasets
├── saved_models/          # Where the trained XGBoost artifacts land
├── src/
│   ├── data_prep.py       # Time-series generation and feature engineering (lags, rolling means)
│   ├── train.py           # Model training, evaluation, and MLflow logging
│   └── monitor.py         # Evidently AI data drift reporting
├── app.py                 # Flask inference API (serving layer)
├── Dockerfile             # Container configuration for the API
├── requirements.txt       # Dependencies
└── .gitignore             # Keeps the repo clean of artifacts and DBs
```

## 4. Quickstart Guide (Local Setup)

If you pull this down, here is how to get it running from scratch. 

**Step 1: Install dependencies**
```bash
pip install -r requirements.txt
```

**Step 2: Spin up the data engine**
```bash
python src/data_prep.py
```
*(This generates 3 years of synthetic retail data, engineers the lag features, and splits it into train/test sets).*

**Step 3: Run training & experiment tracking**
```bash
python src/train.py
```

**Step 4: Check for data drift metrics**
```bash
python src/monitor.py
```
*(Open the generated `data_drift_report.html` in your browser to see how the test data diverges from the training baseline).*

**Step 5: Fire up the MLflow dashboard locally**
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
*(Check this at `localhost:5000` to see your hyperparameter runs and RMSE/MAE metrics).*

**Step 6: Start the inference engine**
*Gotcha warning: Because MLflow hogs port 5000 by default, I mapped the Flask API to port 5001.*
Open a new terminal and run:
```bash
python app.py
```

## 5. Testing the Inference Endpoint

Once your Flask app is running on port 5001, you can hit the `/predict` route. Here is a working `curl` command customized with Windows-friendly escaped quotes so it actually works in `cmd`.

```cmd
curl -X POST http://127.0.0.1:5001/predict -H "Content-Type: application/json" -d "{\"item_id\": 1, \"lag_1\": 21, \"lag_7\": 19, \"rolling_mean_7\": 20.5, \"dow\": 5, \"month\": 12}"
```

**Expected JSON Response:**
```json
{
  "predictions": [
    19.69505500793457
  ]
}
```

*(You can also containerize the API by building the Dockerfile: `docker build -t retail-forecast-api .`)*

## 6. Core Takeaways / Production Mindset

The primary goal of this repository wasn't just to write a `.fit()` script inside a messy Jupyter Notebook. It was to demonstrate how software components actually link up when deploying a predictive service in real production. From tracking regressions in MLflow to verifying data integrity with Evidently and containerizing with Docker—this is what takes a model off a local laptop and puts it into the real world.
