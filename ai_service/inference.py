from datetime import datetime, timezone

import numpy as np
import torch

from .artifacts import Artifacts
from .config import DEVICE
from .schemas import InferResponse
from .state import LocoState


def run_infer(
    readings: list[dict],
    locomotive_id: int,
    state: LocoState,
    art: Artifacts,
) -> InferResponse:
    """
    Core inference step.

    readings  — list of sensor dicts, oldest → newest, length >= fetch_n.
                Extra leading rows are ignored; last fetch_n are used.
    state     — per-locomotive EMA and alert state (mutated in place).
    """
    if len(readings) < art.fetch_n:
        raise ValueError(
            f"Need {art.fetch_n} readings ({art.window_size} input + {art.horizon} future), "
            f"got {len(readings)}"
        )

    rows   = readings[-art.fetch_n:]
    raw    = np.array([[r[c] for c in art.active_cols] for r in rows], dtype=np.float32)
    normed = (raw - art.mean) / art.std

    x_in  = torch.from_numpy(normed[:art.window_size]).unsqueeze(0).to(DEVICE)  # (1, W, F)
    x_fut = torch.from_numpy(normed[art.window_size:]).unsqueeze(0).to(DEVICE)  # (1, H, F)

    with torch.no_grad():
        recon    = art.ae(x_in)
        recon_pf = ((x_in - recon) ** 2).mean(dim=1)       # (1, F) per-feature recon error

        pred     = art.fc(x_in)
        pred_pf  = ((pred - x_fut) ** 2).mean(dim=1)       # (1, F) per-feature pred error

    # Denormalize forecast back to original units: (H, F)
    pred_denorm = pred.squeeze(0).cpu().numpy() * art.std + art.mean
    forecast = [
        {col: round(float(pred_denorm[t, i]), 4) for i, col in enumerate(art.active_cols)}
        for t in range(art.horizon)
    ]

    raw_recon = float(recon_pf.sum())
    raw_pred  = float(pred_pf.sum())

    ema_r, ema_p, ema_c, triggered = state.update_and_alert(raw_recon, raw_pred, art)

    recon_arr = recon_pf.squeeze(0).cpu().numpy()
    pred_arr  = pred_pf.squeeze(0).cpu().numpy()

    # Combined per-feature importance: weighted sum of both error signals
    combined_pf = art.recon_weight * recon_arr + art.pred_weight * pred_arr
    sensor_importance = {
        col: round(float(combined_pf[i]), 6)
        for i, col in enumerate(art.active_cols)
    }

    # Anomalous sensors: those whose importance is >= 1 std above the mean,
    # always at least the single highest contributor
    mean_imp = combined_pf.mean()
    std_imp  = combined_pf.std()
    anomalous_sensors = [
        art.active_cols[i]
        for i, v in enumerate(combined_pf)
        if std_imp > 0 and (v - mean_imp) / std_imp >= 1.0
    ]
    if not anomalous_sensors:
        anomalous_sensors = [art.active_cols[int(combined_pf.argmax())]]
    if not triggered:
        anomalous_sensors = []

    ratio = ema_c / art.thresholds["combined"] if art.thresholds["combined"] > 0 else 0.0
    health = round(max(0.0, (1.0 - ratio)) * 100, 1)  # 100 = perfectly clean, 0 = at/past threshold
    if ratio < 0.75:
        status = "good"
    elif ratio < 1.0:
        status = "warning"
    else:
        status = "danger"

    return InferResponse(
        locomotive_id=locomotive_id,
        timestamp=rows[-1].get("timestamp", datetime.now(timezone.utc).isoformat()),
        alert=triggered,
        health=health,
        status=status,
        sensor_importance=sensor_importance,
        anomalous_sensors=anomalous_sensors,
        forecast=forecast,
    )
