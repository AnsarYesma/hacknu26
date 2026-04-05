import os
import torch
from dotenv import load_dotenv

load_dotenv()

BACKEND_URL   = os.getenv("BACKEND_URL",    "http://localhost:8000")
LOCO_IDS      = [int(x) for x in os.getenv("LOCOMOTIVE_IDS", "1").split(",")]
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL", "30"))
STATS_FILE    = os.getenv("STATS_FILE",    "model_stats.json")
MODEL_AE_PATH = os.getenv("MODEL_AE_PATH", "model_ae.pt")
MODEL_FC_PATH = os.getenv("MODEL_FC_PATH", "model_fcast.pt")
PORT          = int(os.getenv("PORT", "9000"))
LOG_LEVEL     = os.getenv("LOG_LEVEL", "INFO")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
