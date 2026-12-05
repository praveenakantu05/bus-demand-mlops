import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient
from app.main import app
c = TestClient(app)
ROUTINE = dict(route_id="R2", hour=8, day_of_week=2, weather="clear", local_event_level=0,
               prev_trip_passengers=42, avg_passengers_7d=40.0, is_festival=0)

def test_health():
    assert c.get("/health").json()["status"] == "ok"

def test_predict_routine():
    r = c.post("/predict", json=ROUTINE)
    assert r.status_code == 200 and r.json()["estimated_passengers"] >= 0

def test_predict_festival():
    r = c.post("/predict", json={**ROUTINE, "route_id": "R5", "hour": 19, "day_of_week": 6,
                                 "local_event_level": 3, "prev_trip_passengers": 90,
                                 "avg_passengers_7d": 85, "is_festival": 1})
    assert r.status_code == 200 and r.json()["condition"] == "festival"

def test_negative_history_rejected():
    assert c.post("/predict", json={**ROUTINE, "prev_trip_passengers": -5}).status_code == 422

def test_invalid_trip_rejected():
    assert c.post("/predict", json={**ROUTINE, "hour": 30}).status_code == 422
    assert c.post("/predict", json={**ROUTINE, "route_id": "R99"}).status_code == 422
