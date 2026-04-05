import io

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from .artifacts import Artifacts
from .config import DEVICE
from .llm import generate_narrative
from .schemas import AnomalyPeriod, SummarizeResponse

SENSOR_COLS   = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature"]
DENOISE_WIN   = 5       # rolling median window for denoising
MAX_ROWS      = 2000    # downsample target if input is larger
TIMELINE_PTS  = 100     # points in the returned health score timeline
BATCH_SIZE    = 256


# ── Signal processing ─────────────────────────────────────────────────────────

def _denoise(df: pd.DataFrame) -> pd.DataFrame:
    return df.rolling(DENOISE_WIN, min_periods=1, center=True).median()


def _downsample(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) <= MAX_ROWS:
        return df
    factor = len(df) // MAX_ROWS
    return df.groupby(np.arange(len(df)) // factor).mean().reset_index(drop=True)


# ── Scoring ───────────────────────────────────────────────────────────────────

def _score_windows(normed: np.ndarray, art: Artifacts) -> tuple[np.ndarray, np.ndarray]:
    """
    Sliding window with stride = window_size (non-overlapping for speed).
    Returns per-window (recon_pf, pred_pf) arrays, shape (n_windows, n_features).
    """
    W, H, F = art.window_size, art.horizon, art.n_features
    windows, futures = [], []
    i = 0
    while i + W + H <= len(normed):
        windows.append(normed[i: i + W])
        futures.append(normed[i + W: i + W + H])
        i += W

    if not windows:
        return np.empty((0, F)), np.empty((0, F))

    x = torch.from_numpy(np.stack(windows)).to(DEVICE)     # (N, W, F)
    y = torch.from_numpy(np.stack(futures)).to(DEVICE)     # (N, H, F)

    recon_parts, pred_parts = [], []
    dl = DataLoader(TensorDataset(x, y), batch_size=BATCH_SIZE)
    art.ae.eval()
    art.fc.eval()
    with torch.no_grad():
        for xb, yb in dl:
            recon_parts.append(((xb - art.ae(xb)) ** 2).mean(dim=1).cpu().numpy())
            pred_parts.append(((art.fc(xb) - yb) ** 2).mean(dim=1).cpu().numpy())

    return np.concatenate(recon_parts), np.concatenate(pred_parts)


def _ema(x: np.ndarray, alpha: float) -> np.ndarray:
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1 - alpha) * out[i - 1]
    return out


# ── Anomaly period extraction ─────────────────────────────────────────────────

def _find_periods(
    scores: np.ndarray,
    timestamps: list[str],
    threshold: float,
    recon_pf: np.ndarray,
    active_cols: list[str],
) -> list[AnomalyPeriod]:
    periods: list[AnomalyPeriod] = []
    in_alert = False
    start_i  = 0

    for i, s in enumerate(scores):
        if s > threshold and not in_alert:
            start_i  = i
            in_alert = True
        elif s <= threshold and in_alert:
            _append_period(periods, scores, recon_pf, active_cols, timestamps, start_i, i)
            in_alert = False

    if in_alert:
        _append_period(periods, scores, recon_pf, active_cols, timestamps, start_i, len(scores))

    return periods


def _append_period(periods, scores, recon_pf, active_cols, timestamps, s, e):
    severity = float(scores[s:e].mean())
    importance = recon_pf[s:e].mean(axis=0) if len(recon_pf[s:e]) else np.zeros(len(active_cols))
    top = sorted(range(len(active_cols)), key=lambda i: importance[i], reverse=True)[:3]
    periods.append(AnomalyPeriod(
        start=timestamps[s],
        end=timestamps[min(e, len(timestamps) - 1)],
        severity=round(severity, 5),
        top_sensors=[active_cols[i] for i in top],
    ))


# ── Main entry point ──────────────────────────────────────────────────────────

async def run_summarize(
    csv_bytes: bytes,
    locomotive_id: int,
    start: str,
    end: str,
    art: Artifacts,
) -> SummarizeResponse:
    # 1. Parse
    df_raw = pd.read_csv(io.BytesIO(csv_bytes))
    missing = [c for c in SENSOR_COLS if c not in df_raw.columns]
    if missing:
        raise ValueError(f"CSV missing expected columns: {missing}")

    timestamps_raw = df_raw["timestamp"].astype(str).tolist() if "timestamp" in df_raw.columns else \
                     [str(i) for i in range(len(df_raw))]

    df = df_raw[SENSOR_COLS].copy()

    # 2. Denoise
    df = _denoise(df)

    # 3. Downsample
    n_orig = len(df)
    if n_orig > MAX_ROWS:
        factor   = n_orig // MAX_ROWS
        ts_ds    = [timestamps_raw[i * factor] for i in range(len(df) // factor)]
        df       = _downsample(df)
        timestamps = ts_ds[: len(df)]
    else:
        timestamps = timestamps_raw[: len(df)]
        df = df.reset_index(drop=True)

    # 4. Normalize
    mean = art.mean
    std  = art.std
    normed = ((df.values.astype(np.float32) - mean) / std)

    # 5 & 6. Score + smooth
    recon_pf, pred_pf = _score_windows(normed, art)
    n_windows = len(recon_pf)

    if n_windows == 0:
        # Not enough data for even one window — return healthy stub
        return SummarizeResponse(
            locomotive_id=locomotive_id,
            period={"start": start, "end": end},
            overall_health="healthy",
            alert_fraction=0.0,
            health_score_timeline=[],
            anomaly_periods=[],
            sensor_importance={c: 0.0 for c in SENSOR_COLS},
            narrative="Insufficient data to produce an analysis.",
        )

    recon_scores = recon_pf.sum(axis=1)
    pred_scores  = pred_pf.sum(axis=1)
    comb_scores  = art.recon_weight * recon_scores + art.pred_weight * pred_scores
    smooth       = _ema(comb_scores, art.ema_alpha)

    # Map window indices back to timestamps (each window starts at i * window_size)
    win_ts = [timestamps[min(i * art.window_size, len(timestamps) - 1)] for i in range(n_windows)]

    # 7. Anomaly periods
    thr     = art.thresholds["combined"]
    periods = _find_periods(smooth, win_ts, thr, recon_pf, SENSOR_COLS)

    # 8. Alert fraction + health label
    alert_flags    = smooth > thr
    alert_fraction = float(alert_flags.mean())
    if alert_fraction == 0.0:
        overall_health = "good"
    elif alert_fraction < 0.15:
        overall_health = "warning"
    else:
        overall_health = "danger"

    # 9. Sensor importance (average recon error across anomaly windows)
    anomaly_mask = alert_flags
    importance_arr = recon_pf[anomaly_mask].mean(axis=0) if anomaly_mask.any() else recon_pf.mean(axis=0)
    sensor_importance = {c: round(float(importance_arr[i]), 6) for i, c in enumerate(SENSOR_COLS)}
    top_sensors = sorted(sensor_importance, key=sensor_importance.get, reverse=True)[:3]

    # 10. Timeline (~100 evenly sampled points)
    step     = max(1, n_windows // TIMELINE_PTS)
    timeline = [
        {"timestamp": win_ts[i], "health": round(max(0.0, 1.0 - float(smooth[i]) / thr) * 100, 1)}
        for i in range(0, n_windows, step)
    ]

    # 11. LLM narrative
    narrative = generate_narrative(
        locomotive_id=locomotive_id,
        start=start,
        end=end,
        overall_health=overall_health,
        alert_fraction=alert_fraction,
        anomaly_periods=[p.model_dump() for p in periods],
        top_sensors=top_sensors,
    )

    return SummarizeResponse(
        locomotive_id=locomotive_id,
        period={"start": start, "end": end},
        overall_health=overall_health,
        alert_fraction=round(alert_fraction, 4),
        health_score_timeline=timeline,
        anomaly_periods=periods,
        sensor_importance=sensor_importance,
        narrative=narrative,
    )
