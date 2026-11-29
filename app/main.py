import json
import logging
import os
import sys
from functools import lru_cache

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

FEATURES = [
    "highway_distance_km",
    "nearby_pumps",
    "price_rs",
    "trucks_passing",
    "temp_c",
    "staff",
    "ownership",
    "zone",
]


class JsonFormatter(logging.Formatter):
    def format(self, record):
        entry = {
            "time": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        entry.update(getattr(record, "extra_fields", {}))
        return json.dumps(entry)


logger = logging.getLogger("mp175-api")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    highway_distance_km: float
    nearby_pumps: int
    price_rs: float = Field(..., le=150)
    trucks_passing: float
    temp_c: float
    staff: float = Field(..., ge=1.5)
    ownership: str
    zone: str


@lru_cache(maxsize=1)
def get_model():
    return joblib.load(os.environ.get("MODEL_PATH", "models/model.joblib"))


app = FastAPI(title="MP175 Fuel Station Daily Sales API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    row = pd.DataFrame([req.model_dump()], columns=FEATURES)
    litres = float(get_model().predict(row)[0])
    logger.info(
        "prediction",
        extra={"extra_fields": {"input": req.model_dump(), "litres_per_day": litres}},
    )
    return {"litres_per_day": litres}
