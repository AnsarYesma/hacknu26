# AI Service API

Base URL: `http://localhost:9000`

---

## POST /summarize

Retrospective batch analysis over a historical CSV file.

Scores the entire file in batch, extracts anomaly periods, and generates a plain-English narrative via GPT-4o-mini.

**Request** `multipart/form-data`

| Field | Type | Description |
|---|---|---|
| `locomotive_id` | int | Locomotive identifier (up to 6 digits) |
| `start` | string | Period start timestamp (informational, passed to LLM) |
| `end` | string | Period end timestamp (informational, passed to LLM) |
| `file` | CSV file | Sensor data — must include `timestamp, TP2, TP3, H1, DV_pressure, Reservoirs, Oil_temperature`. Extra columns are ignored. |

Minimum rows required: `window_size + horizon` (default 90). Returns an empty stub if insufficient data.

**Example**
```bash
curl -X POST http://localhost:9000/summarize \
  -F "locomotive_id=L-001" \
  -F "start=2024-01-01 00:00:00" \
  -F "end=2024-01-02 00:00:00" \
  -F "file=@data.csv"
```

**Response**
```json
{
  "locomotive_id": 123456,
  "period": {
    "start": "2024-01-01 00:00:00",
    "end": "2024-01-02 00:00:00"
  },
  "overall_health": "warning",
  "alert_fraction": 0.08,
  "health_score_timeline": [
    { "timestamp": "2024-01-01 00:00:00", "health": 87.0 }
    // ~100 evenly sampled points, health in [0, 100]
  ],
  "anomaly_periods": [
    {
      "start": "2024-01-01 06:12:00",
      "end": "2024-01-01 06:48:00",
      "severity": 0.214,
      "top_sensors": ["TP2", "DV_pressure", "H1"]
    }
  ],
  "sensor_importance": {
    "TP2": 0.031,
    "TP3": 0.008,
    "H1": 0.019,
    "DV_pressure": 0.027,
    "Reservoirs": 0.006,
    "Oil_temperature": 0.004
  },
  "narrative": "Locomotive L-001 experienced intermittent anomalies between 06:12 and 06:48..."
}
```

**Fields**

| Field | Type | Description |
|---|---|---|
| `overall_health` | string | `"good"` / `"warning"` / `"danger"` based on alert fraction |
| `alert_fraction` | float | Fraction of scored windows that exceeded the anomaly threshold |
| `health_score_timeline` | list | ~100 sampled `{timestamp, health}` points for charting, `health` in `[0, 1]` |
| `anomaly_periods` | list | Contiguous time ranges above threshold with severity and top sensors |
| `sensor_importance` | dict | Average per-sensor anomaly contribution during alert windows |
| `narrative` | string | GPT-4o-mini diagnostic summary in Russian |

---

## Background Poller

The service automatically polls `GET {BACKEND_URL}/api/state` every `POLL_INTERVAL` seconds for each locomotive in `LOCOMOTIVE_IDS`, runs inference, and posts results to `POST {BACKEND_URL}/api/analysis`.

**Your backend must implement:**

`GET /api/state?locomotive_id=L-001&last_n=90`
```json
{
  "readings": [
    {
      "timestamp": "2024-01-01 00:00:00",
      "TP2": 8.3,
      "TP3": 8.1,
      "H1": 2.3,
      "DV_pressure": 0.0,
      "Reservoirs": 8.3,
      "Oil_temperature": 76.2
    }
    // ... 89 more
  ]
}
```

`POST /api/analysis`
```json
{
  "locomotive_id": 123456,
  "timestamp": "2024-01-01 00:01:29",
  "alert": false,
  "health": 87.0,
  "status": "good",
  "sensor_importance": {
    "TP2": 0.012341,
    "TP3": 0.003201,
    "H1": 0.008912,
    "DV_pressure": 0.009871,
    "Reservoirs": 0.002341,
    "Oil_temperature": 0.001234
  },
  "anomalous_sensors": [],
  "forecast": [
    {"TP2": 8.31, "TP3": 8.12, "H1": 2.29, "DV_pressure": 0.01, "Reservoirs": 8.30, "Oil_temperature": 76.3},
    // ... 29 more steps
  ]
}
```

| Field | Type | Description |
|---|---|---|
| `locomotive_id` | int | Locomotive identifier (up to 6 digits) |
| `timestamp` | string | Timestamp of the last reading in the window |
| `alert` | bool | `true` if 3 of the last 5 smoothed scores exceeded the threshold |
| `health` | float | `100` = perfectly clean, `0` = at/past threshold, scale `[0, 100]` |
| `status` | string | `"good"` / `"warning"` / `"danger"` |
| `sensor_importance` | dict | Per-sensor combined anomaly score (recon + pred error) |
| `anomalous_sensors` | list | Sensors with z-score ≥ 1 among all features. Empty when `alert=false` |
| `forecast` | list | Predicted next `horizon` steps (default 30) in original sensor units, oldest → newest |
