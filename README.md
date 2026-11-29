# G085 — MP175 Fuel Station Daily Sales (Jaipur)

**Group:** G085  
**Problem:** MP175

| Enrolment | Name |
|---|---|
| S24CSEU0492 | Shakshi Sharma |
| S24CSEU0828 | Devansh Kumar |

## Description

A regression model that predicts `litres_per_day` (fuel sold in a day) for a
fuel station from its location, price, traffic, weather and staffing. The
model is served by a FastAPI service (`app/main.py`), packaged with Docker
(`mp175-api:1.0`), tested in GitHub Actions and described for Kubernetes in
`k8s/`.

## Run the tests

```bash
pip install -r requirements.txt
pytest
```

The tests build a tiny model on fake data, so no CSV or real model is needed.

## Run the API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Or with Docker:

```bash
docker build -t mp175-api:1.0 .
docker run -p 8000:8000 mp175-api:1.0
```

Example request:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"highway_distance_km": 2.5, "nearby_pumps": 3, "price_rs": 105, "trucks_passing": 400, "temp_c": 35, "staff": 4, "ownership": "private", "zone": "Highway"}'
```

`GET /health` returns `{"status": "ok"}`. `price_rs` above 150 or `staff`
below 1.5 is rejected with status 422.
