import json
import logging

import numpy as np
import torch

from .config import DEVICE, MODEL_AE_PATH, MODEL_FC_PATH, STATS_FILE
from .models import LSTMAutoencoder, LSTMForecaster

log = logging.getLogger(__name__)


class Artifacts:
    """Loaded models, normalization stats, and calibrated thresholds."""

    def __init__(self) -> None:
        with open(STATS_FILE) as f:
            stats = json.load(f)

        hp = stats["hyperparams"]
        self.active_cols  = stats["active_cols"]
        self.n_features   = len(self.active_cols)
        self.window_size:  int   = hp["window_size"]
        self.horizon:      int   = hp["horizon"]
        self.ema_alpha:    float = hp["ema_alpha"]
        self.recon_weight: float = hp["recon_weight"]
        self.pred_weight:  float = hp["pred_weight"]
        self.alert_m:      int   = hp["alert_m"]
        self.alert_n:      int   = hp["alert_n"]

        self.mean = np.array([stats["mean"].get(c, 0.0) for c in self.active_cols], dtype=np.float32)
        self.std  = np.array([stats["std"].get(c,  1.0) for c in self.active_cols], dtype=np.float32)
        self.thresholds: dict[str, float] = stats["thresholds"]

        hidden = hp["hidden_dim"]
        latent = hp["latent_dim"]
        layers = hp["n_layers"]

        self.ae = LSTMAutoencoder(self.n_features, self.window_size, hidden, latent, layers).to(DEVICE)
        self.ae.load_state_dict(torch.load(MODEL_AE_PATH, map_location=DEVICE))
        self.ae.eval()

        self.fc = LSTMForecaster(self.n_features, self.window_size, self.horizon, hidden, layers).to(DEVICE)
        self.fc.load_state_dict(torch.load(MODEL_FC_PATH, map_location=DEVICE))
        self.fc.eval()

        log.info("Models loaded | device=%s | features=%s", DEVICE, self.active_cols)
        log.info(
            "Thresholds — recon=%.5f  pred=%.5f  combined=%.5f",
            self.thresholds["recon"], self.thresholds["pred"], self.thresholds["combined"],
        )

    @property
    def fetch_n(self) -> int:
        """Total readings needed per inference: input window + actual future."""
        return self.window_size + self.horizon
