import asyncio
import logging
from collections import defaultdict

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from .artifacts import Artifacts
from .config import LOCO_IDS, LOG_LEVEL, POLL_INTERVAL, PORT
from .poller import polling_loop
from .schemas import SummarizeResponse
from .state import LocoState
from .summarize import run_summarize

logging.basicConfig(level=LOG_LEVEL, format="%(asctime)s %(levelname)-8s %(message)s")
log = logging.getLogger(__name__)

app = FastAPI(title="Locomotive AI Service", version="1.0")

_art: Artifacts
_states: dict[int, LocoState] = defaultdict(LocoState)


@app.on_event("startup")
async def startup() -> None:
    global _art
    _art = Artifacts()
    log.info("Auto-polling %s every %ds", LOCO_IDS, POLL_INTERVAL)
    asyncio.create_task(polling_loop(_states, _art))


@app.post("/summarize", response_model=SummarizeResponse)
async def summarize(
    locomotive_id: int = Form(...),
    start:         str = Form(...),
    end:           str = Form(...),
    file:          UploadFile = File(...),
) -> SummarizeResponse:
    """
    Upload a noisy 100-column CSV for a given locomotive + time window.
    Returns a structured health report with anomaly periods and an LLM narrative.
    """
    csv_bytes = await file.read()
    try:
        return await run_summarize(csv_bytes, locomotive_id, start, end, _art)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


if __name__ == "__main__":
    uvicorn.run("ai_service.main:app", host="0.0.0.0", port=PORT, reload=False)
