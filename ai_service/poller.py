import asyncio
import logging

import httpx

from .artifacts import Artifacts
from .config import BACKEND_URL, LOCO_IDS, POLL_INTERVAL
from .inference import run_infer
from .state import LocoState

log = logging.getLogger(__name__)


async def _poll_one(
    loco_id: int,
    states: dict[int, LocoState],
    art: Artifacts,
    client: httpx.AsyncClient,
) -> None:
    # 1. Fetch latest readings from backend
    try:
        resp = await client.get(
            f"{BACKEND_URL}/api/state",
            params={"locomotive_id": loco_id, "last_n": art.fetch_n},
            timeout=10.0,
        )
        resp.raise_for_status()
    except Exception as exc:
        log.warning("[%s] GET /api/state failed: %s", loco_id, exc)
        return

    readings = resp.json().get("readings", [])
    if len(readings) < art.fetch_n:
        log.debug("[%s] only %d/%d readings — waiting for more data", loco_id, len(readings), art.fetch_n)
        return

    # 2. Run inference
    result = run_infer(readings, loco_id, states[loco_id], art)

    # 3. Post analysis back to backend
    try:
        resp = await client.post(
            f"{BACKEND_URL}/api/analysis",
            json=result.model_dump(),
            timeout=10.0,
        )
        resp.raise_for_status()
    except Exception as exc:
        log.warning("[%s] POST /api/analysis failed: %s", loco_id, exc)
        return

    log.info(
        "[%s] alert=%-5s  health=%.4f  status=%s  anomalous=%s",
        loco_id, result.alert,
        result.health, result.status, result.anomalous_sensors,
    )


async def polling_loop(states: dict[int, LocoState], art: Artifacts) -> None:
    """Runs forever: polls all locomotives in parallel every POLL_INTERVAL seconds."""
    async with httpx.AsyncClient() as client:
        while True:
            await asyncio.gather(
                *[_poll_one(lid, states, art, client) for lid in LOCO_IDS]
            )
            await asyncio.sleep(POLL_INTERVAL)
