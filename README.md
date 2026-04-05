# Locomotive AI Service

Anomaly detection microservice for locomotive air compressor telemetry. Uses a dual-signal LSTM architecture (autoencoder + forecaster) to compute a real-time health index and detect sensor anomalies.

## Architecture

- **LSTM Autoencoder** — detects unusual sensor patterns via reconstruction error
- **LSTM Forecaster** — detects unexpected trajectories via prediction error
- Both signals combined into a single `health` score `[0, 100]`
- EMA smoothing + persistence alerting (3 of 5 windows) to suppress false positives

## Requirements

- Python 3.11+
- Model artifacts: `model_ae.pt`, `model_fcast.pt`, `model_stats.json`
- OpenAI API key (for `/summarize` narrative generation)

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-...
BACKEND_URL=http://your-backend:8000
LOCOMOTIVE_IDS=123456
POLL_INTERVAL=30
STATS_FILE=model_stats.json
MODEL_AE_PATH=model_ae.pt
MODEL_FC_PATH=model_fcast.pt
PORT=9000
```

Place model artifacts in the project root alongside `.env`.

## Run

```bash
python -m ai_service.main
```

Service starts on port `9000` and immediately begins polling the backend every `POLL_INTERVAL` seconds.

## Docker

```bash
docker build -t ai-service .
docker run -d --restart=always --env-file .env -p 9000:9000 ai-service
```

## Local Testing (Mock Backend)

```bash
# Terminal 1 — mock backend serving dataset with growing noise
python -m ai_service.mock_backend

# Terminal 2 — AI service
python -m ai_service.main
```

The mock backend reads `dataset_mock.csv` and injects increasing noise over 200 polls to trigger alerts.

Test `/summarize`:
```bash
curl -X POST http://localhost:9000/summarize \
  -F "locomotive_id=123456" \
  -F "start=2020-07-04 19:52:36" \
  -F "end=2020-07-05 01:22:49" \
  -F "file=@summarize_test.csv"
```

## Backend Integration

The service expects two endpoints on `BACKEND_URL`:

- `GET /api/state?locomotive_id=123456&last_n=90` — returns last 90 sensor readings
- `POST /api/analysis` — receives inference results every poll

See [ai_service/API.md](ai_service/API.md) for full request/response schemas.

## Sensors

| Sensor | Description |
|---|---|
| `TP2` | Pressure at compressor output |
| `TP3` | Pressure at pneumatic panel |
| `H1` | Motor current |
| `DV_pressure` | Solenoid valve pressure |
| `Reservoirs` | Air reservoir pressure |
| `Oil_temperature` | Compressor oil temperature |
