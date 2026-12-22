from app import app


def test_predict():
    row = {"item_id": 1, "lag_1": 20, "lag_7": 22, "rolling_mean_7": 21, "dow": 5, "month": 12}
    res = app.test_client().post("/predict", json=row)
    assert res.status_code == 200
    assert len(res.get_json()["predictions"]) == 1


def test_missing_feature():
    res = app.test_client().post("/predict", json={"item_id": 1})
    assert res.status_code == 400
