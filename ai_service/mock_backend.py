# mock_backend.py
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, Query

SENSOR_COLS = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature"]
CSV_PATH    = "../dataset_mock.csv"   # ← your test CSV

# Degradation ramp: noise scale grows linearly from 0 to NOISE_MAX
# over DEGRADE_OVER_TICKS polls, then stays at NOISE_MAX.
DEGRADE_OVER_TICKS = 200   # ticks until full degradation
NOISE_MAX          = 3.0   # in units of per-sensor std (large enough to push scores above threshold)

app = FastAPI()
df  = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
_cursor: dict[int, int] = {}   # per-locomotive cursor position
_ticks:  dict[int, int] = {}   # per-locomotive poll count (drives degradation ramp)

rng = np.random.default_rng(42)


def _add_degradation(rows: pd.DataFrame, tick: int) -> pd.DataFrame:
    """Inject growing noise + a slow drift on the two most informative sensors."""
    rows = rows.copy()
    ramp = min(tick / DEGRADE_OVER_TICKS, 1.0)   # 0.0 → 1.0

    noise_scale = ramp * NOISE_MAX
    noise = rng.normal(0, noise_scale, size=rows[SENSOR_COLS].shape)
    rows[SENSOR_COLS] += noise

    # Also add a slow upward drift on TP2 and DV_pressure to create a trend
    drift = ramp * 5.0 * np.linspace(0, 1, len(rows))
    rows["TP2"]         += drift
    rows["DV_pressure"] -= drift   # pressure drops as system degrades

    return rows


@app.get("/api/state")
def get_state(locomotive_id: int, last_n: int = Query(90)):
    pos  = _cursor.get(locomotive_id, 0)
    tick = _ticks.get(locomotive_id, 0)

    end  = min(pos + last_n, len(df))
    rows = df.iloc[max(0, end - last_n): end].copy()

    rows = _add_degradation(rows, tick)

    _cursor[locomotive_id] = min(pos + 1, len(df) - last_n)
    _ticks[locomotive_id]  = tick + 1

    readings = rows[["timestamp"] + SENSOR_COLS].copy()
    readings["timestamp"] = readings["timestamp"].astype(str)
    return {"readings": readings.to_dict(orient="records")}


@app.post("/api/analysis")
def post_analysis(body: dict):
    print(f"[analysis] {body['locomotive_id']}  alert={body['alert']}  "
          f"health={body['health']:.4f}  status={body['status']}  "
          f"anomalous={body['anomalous_sensors']}")
    return {"ok": True}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)