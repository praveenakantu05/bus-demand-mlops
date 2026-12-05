"""Task 4: FastAPI serving with /health and /predict."""
import os, sys, joblib, pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal, Optional
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from features import engineer, validate, NUM, CAT

app = FastAPI(title="Bus Passenger Demand API")
model = joblib.load(os.path.join(ROOT, "models", "production_model.joblib"))

class Trip(BaseModel):
    route_id: Literal["R1", "R2", "R3", "R4", "R5"]
    hour: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)
    weather: Literal["clear", "rain", "cloudy"]
    local_event_level: int = Field(ge=0, le=3)
    prev_trip_passengers: int = Field(ge=0)
    avg_passengers_7d: Optional[float] = Field(default=None, ge=0)
    is_festival: int = Field(ge=0, le=1)

@app.get("/health")
def health():
    return {"status": "ok", "model": "bus_demand_model@production (trained on V2)"}

@app.post("/predict")
def predict(trip: Trip):
    try:
        df = engineer(validate(pd.DataFrame([trip.model_dump()])))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    pred = float(model.predict(df[NUM + CAT])[0])
    return {"estimated_passengers": max(0, round(pred)), "condition": "festival" if trip.is_festival else "routine"}
