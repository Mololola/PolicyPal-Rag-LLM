import json
import logging

from rag.guardrails import mask_pii

log = logging.getLogger("telemetry")


def log_request(route: str, question: str, **fields) -> None:
    """One JSON line per request. Questions are masked; answers and retrieved passages are never logged."""
    log.info(json.dumps({"route": route, "question": mask_pii(question), **fields}))
