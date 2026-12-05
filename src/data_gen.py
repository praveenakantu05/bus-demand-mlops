"""Task 1: Synthetic data generation + versioning (V1 routine, V2 = V1 + festival)."""
import numpy as np, pandas as pd, json, os

ROUTES = {"R1": 40, "R2": 30, "R3": 25, "R4": 35, "R5": 20}   # base demand per route
WEATHER = ["clear", "rain", "cloudy"]

def make_records(n, festival, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        route = rng.choice(list(ROUTES))
        hour = int(rng.integers(5, 23))
        dow = int(rng.integers(0, 7))
        weather = rng.choice(WEATHER, p=[0.6, 0.2, 0.2])
        event = int(rng.integers(0, 4)) if festival else int(rng.integers(0, 2))
        base = ROUTES[route]
        peak = 1.5 if hour in (7, 8, 9, 17, 18, 19) else 1.0
        wk = 0.8 if dow >= 5 else 1.0
        if festival:  # more people + redistributed: weekends/evenings & R5 (temple route) get busy
            wk = 1.3 if dow >= 5 else 1.1
            peak = 1.6 if hour >= 16 else 1.1
            base = base * (1.8 if route == "R5" else 1.3)
        rain = 0.85 if weather == "rain" else 1.0
        mean = base * peak * wk * rain + 6 * event
        avg7 = max(0, mean * rng.normal(1, 0.1))
        prev = max(0, mean * rng.normal(1, 0.15))
        y = max(0, round(0.5 * mean + 0.3 * prev + 0.2 * avg7 + rng.normal(0, 4)))
        rows.append(dict(route_id=route, hour=hour, day_of_week=dow, weather=weather,
                         local_event_level=event, prev_trip_passengers=round(prev),
                         avg_passengers_7d=round(avg7, 1), is_festival=int(festival),
                         passengers=int(y)))
    df = pd.DataFrame(rows)
    # inject a few missing values (realistic sensor gaps) -> handled by imputer
    idx = df.sample(frac=0.03, random_state=seed).index
    df.loc[idx, "avg_passengers_7d"] = np.nan
    return df

def main(out="data"):
    os.makedirs(out, exist_ok=True)
    routine = make_records(300, False, 1)
    festival = make_records(130, True, 2)
    # Common held-out test set reserved BEFORE training (from both conditions)
    ho_r = routine.sample(50, random_state=7); ho_f = festival.sample(30, random_state=7)
    holdout = pd.concat([ho_r, ho_f]).reset_index(drop=True)
    v1 = routine.drop(ho_r.index).reset_index(drop=True)                     # 250 routine
    v2 = pd.concat([v1, festival.drop(ho_f.index)]).reset_index(drop=True)    # 250 + 100 festival
    v1.to_csv(f"{out}/bus_demand_v1.csv", index=False)
    v2.to_csv(f"{out}/bus_demand_v2.csv", index=False)
    holdout.to_csv(f"{out}/holdout_test.csv", index=False)
    log = {"v1": {"rows": len(v1), "desc": "Routine travel only"},
           "v2": {"rows": len(v2), "added": len(v2) - len(v1),
                  "desc": "V1 + 100 festival records: higher demand, shifted to evenings/weekends, R5 surge, event level up to 3"},
           "holdout": {"rows": len(holdout), "routine": len(ho_r), "festival": len(ho_f),
                       "desc": "Reserved before training, never used for fitting or tuning"}}
    json.dump(log, open(f"{out}/data_versions.json", "w"), indent=2)
    print(json.dumps(log, indent=2))

if __name__ == "__main__":
    main()
