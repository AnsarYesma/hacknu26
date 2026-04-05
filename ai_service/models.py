import torch.nn as nn


class LSTMAutoencoder(nn.Module):
    """
    Encodes a window of sensor vectors into a latent vector, then decodes back.
    Anomaly signal = per-feature reconstruction MSE.
    """

    def __init__(self, n_features: int, window_size: int, hidden: int, latent: int, n_layers: int):
        super().__init__()
        drop = 0.1 if n_layers > 1 else 0.0
        self.window_size = window_size
        self.enc_proj    = nn.Linear(n_features, hidden)
        self.enc_lstm    = nn.LSTM(hidden, hidden, n_layers, batch_first=True, dropout=drop)
        self.to_latent   = nn.Linear(hidden, latent)
        self.from_latent = nn.Linear(latent, hidden)
        self.dec_lstm    = nn.LSTM(hidden, hidden, n_layers, batch_first=True, dropout=drop)
        self.dec_proj    = nn.Linear(hidden, n_features)

    def forward(self, x):                                   # (B, W, F) → (B, W, F)
        h = self.enc_proj(x)
        _, (hn, _) = self.enc_lstm(h)
        z = self.to_latent(hn[-1])
        d = self.from_latent(z).unsqueeze(1).expand(-1, self.window_size, -1)
        out, _ = self.dec_lstm(d)
        return self.dec_proj(out)


class LSTMForecaster(nn.Module):
    """
    Predicts the next `horizon` sensor vectors from the past `window_size` vectors.
    Anomaly signal = residual MSE between prediction and realised future sensor values.
    """

    def __init__(self, n_features: int, window_size: int, horizon: int, hidden: int, n_layers: int):
        super().__init__()
        drop = 0.1 if n_layers > 1 else 0.0
        self.horizon    = horizon
        self.n_features = n_features
        self.enc_proj   = nn.Linear(n_features, hidden)
        self.lstm       = nn.LSTM(hidden, hidden, n_layers, batch_first=True, dropout=drop)
        self.head       = nn.Linear(hidden, horizon * n_features)

    def forward(self, x):                                   # (B, W, F) → (B, H, F)
        h = self.enc_proj(x)
        _, (hn, _) = self.lstm(h)
        return self.head(hn[-1]).view(-1, self.horizon, self.n_features)
