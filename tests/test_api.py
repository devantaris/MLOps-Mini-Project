import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from app import main

NUMERIC = ["highway_distance_km", "nearby_pumps", "price_rs", "trucks_passing", "temp_c", "staff"]
CATEGORICAL = ["ownership", "zone"]

VALID = {
    "highway_distance_km": 2.5,
    "nearby_pumps": 3,
    "price_rs": 105.0,
    "trucks_passing": 400,
    "temp_c": 35.0,
    "staff": 4,
    "ownership": "private",
    "zone": "Highway",
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    fake = pd.DataFrame(
        {
            "highway_distance_km": [1.0, 5.0, 10.0, 2.0],
            "nearby_pumps": [1, 2, 4, 3],
            "price_rs": [100.0, 104.0, 108.0, 102.0],
            "trucks_passing": [500, 200, 50, 300],
            "temp_c": [30.0, 35.0, 40.0, 25.0],
            "staff": [3, 4, 5, 2],
            "ownership": ["private", "public_sector", "cooperative", "private"],
            "zone": ["Highway", "City", "Industrial", "City"],
        }
    )
    y = [9000.0, 6000.0, 4000.0, 7000.0]
    pipe = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        ("num", "passthrough", NUMERIC),
                        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                    ]
                ),
            ),
            ("model", LinearRegression()),
        ]
    ).fit(fake, y)
    path = tmp_path / "model.joblib"
    joblib.dump(pipe, path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    main.get_model.cache_clear()
    yield TestClient(main.app)
    main.get_model.cache_clear()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_valid(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    assert isinstance(r.json()["litres_per_day"], float)


@pytest.mark.parametrize("field,value", [("price_rs", 151), ("staff", 1.0)])
def test_client_rules_give_422(client, field, value):
    r = client.post("/predict", json={**VALID, field: value})
    assert r.status_code == 422


def test_missing_field_gives_422(client):
    body = dict(VALID)
    body.pop("zone")
    assert client.post("/predict", json=body).status_code == 422
