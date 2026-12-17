import re
import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

MAX_QUESTION_CHARS = 1000
RATE_LIMIT_PER_MINUTE = 20

# Control characters except tab and newline: invisible in logs and UIs, and a way to hide instructions in a question.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

_PII = [
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[EMAIL]"),
    # UK mobiles and landlines: 07700 900123, +44 7700 900123, 020 7946 0958.
    (re.compile(r"(?:\+44\s?|\b0)\d(?:\s?\d){8,9}\b"), "[PHONE]"),
    # Policy, account or student numbers: letters followed by 6 or more digits, e.g. POL-12345678.
    (re.compile(r"\b[A-Za-z]{2,4}[-/]?\d{6,}\b"), "[REFERENCE]"),
]


def clean_question(text: str) -> str:
    """Strip control characters and enforce the length limit (HTTP 400)."""
    text = _CONTROL.sub("", text).strip()
    if not text:
        raise HTTPException(400, "The question is empty.")
    if len(text) > MAX_QUESTION_CHARS:
        raise HTTPException(400, f"The question is {len(text)} characters long; the limit is {MAX_QUESTION_CHARS}.")
    return text


def mask_pii(text: str) -> str:
    for pattern, placeholder in _PII:
        text = pattern.sub(placeholder, text)
    return text


class RateLimiter:
    """Sliding-window limit per client IP, kept in memory.

    One process only: with several instances behind a load balancer each would count separately, so a deployment
    should also limit at the edge (e.g. a WAF rate rule), where the real client IP is known.
    """

    def __init__(self, limit: int, window_seconds: float = 60):
        self.limit = limit
        self.window = window_seconds
        self.hits: dict[str, deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()

    def __call__(self, request: Request) -> None:
        client = request.client.host if request.client else "unknown"
        now = time.monotonic()
        with self.lock:
            hits = self.hits[client]
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                retry_after = int(self.window - (now - hits[0])) + 1
                raise HTTPException(429, "Too many requests. Try again shortly.", headers={"Retry-After": str(retry_after)})
            hits.append(now)
