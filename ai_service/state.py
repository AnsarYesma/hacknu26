from typing import Optional

from .artifacts import Artifacts


class LocoState:
    """
    Per-locomotive runtime state: EMA values and the alert persistence window.
    Shared between the background poller and the on-demand /infer endpoint.
    """

    def __init__(self) -> None:
        self.ema_recon: Optional[float] = None
        self.ema_pred:  Optional[float] = None
        self.ema_comb:  Optional[float] = None
        self.recent_flags: list[int] = []

    def update_and_alert(
        self,
        raw_recon: float,
        raw_pred: float,
        art: Artifacts,
    ) -> tuple[float, float, float, bool]:
        """
        Apply EMA smoothing to raw scores, check persistence alert.
        Returns (ema_recon, ema_pred, ema_comb, alert_triggered).
        """

        def ema(prev: Optional[float], val: float) -> float:
            return val if prev is None else art.ema_alpha * val + (1 - art.ema_alpha) * prev

        self.ema_recon = ema(self.ema_recon, raw_recon)
        self.ema_pred  = ema(self.ema_pred,  raw_pred)
        raw_comb       = art.recon_weight * raw_recon + art.pred_weight * raw_pred
        self.ema_comb  = ema(self.ema_comb, raw_comb)

        self.recent_flags.append(int(self.ema_comb > art.thresholds["combined"]))
        if len(self.recent_flags) > art.alert_n:
            self.recent_flags.pop(0)

        triggered = sum(self.recent_flags) >= art.alert_m
        return self.ema_recon, self.ema_pred, self.ema_comb, triggered
