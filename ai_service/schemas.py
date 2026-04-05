from pydantic import BaseModel, Field


class SensorReading(BaseModel):
    timestamp:       str
    TP2:             float
    TP3:             float
    H1:              float
    DV_pressure:     float
    Reservoirs:      float
    Oil_temperature: float


class InferRequest(BaseModel):
    locomotive_id: int
    # Provide window_size + horizon readings (oldest → newest).
    # First window_size rows = input window.
    # Last horizon rows     = actual future (used to score the forecaster).
    window: list[SensorReading] = Field(..., min_length=1)


class InferResponse(BaseModel):
    locomotive_id:     int
    timestamp:         str
    alert:             bool
    health:            float        # 100 = perfectly clean, 0 = at/past threshold, scale [0, 100]
    status:            str          # "good" | "warning" | "danger"
    sensor_importance: dict[str, float]
    anomalous_sensors: list[str]    # sensors whose combined error is a statistical outlier (z-score >= 1)
    forecast:          list[dict]   # predicted next horizon steps: [{TP2, TP3, ...}] in original units


class AnomalyPeriod(BaseModel):
    start:       str
    end:         str
    severity:    float       # mean combined score during this period
    top_sensors: list[str]


class SummarizeResponse(BaseModel):
    locomotive_id:          int
    period:                 dict                # {start, end}
    overall_health:         str                 # "good" | "warning" | "danger"
    alert_fraction:         float
    health_score_timeline:  list[dict]          # [{timestamp, health}] ~100 sampled points, health in [0, 100]
    anomaly_periods:        list[AnomalyPeriod]
    sensor_importance:      dict[str, float]
    narrative:              str
