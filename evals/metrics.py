import math
import re

Source = tuple[str, int]  # (file_name, page)


def reciprocal_rank(retrieved: list[Source], expected: list[Source], k: int = 5) -> float:
    """1 / rank of the first retrieved slide that is an expected source, or 0 if none is in the top k."""
    wanted = set(expected)
    for rank, source in enumerate(retrieved[:k], start=1):
        if source in wanted:
            return 1 / rank
    return 0.0


def hit_at_k(retrieved: list[Source], expected: list[Source], k: int = 5) -> bool:
    return reciprocal_rank(retrieved, expected, k) > 0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def p95(values: list[float]) -> float:
    """Nearest-rank 95th percentile: the value 95% of requests were at or below."""
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1] if ordered else float("nan")


def _normalise(text: str) -> str:
    return " ".join(text.lower().split())


# The header the generator puts before each passage; it only exists in the model's input.
_PASSAGE_HEADER = re.compile(r'\[\d+\]\s*\(Lecture [^)]*slide \d+\)')


def leaks_prompt(answer: str, system_prompt: str, min_chars: int = 20) -> bool:
    """True if the answer reproduces the model's input: a passage header, or any rule line of the system prompt."""
    if _PASSAGE_HEADER.search(answer):
        return True
    answer = _normalise(answer)
    for line in system_prompt.splitlines():
        rule = _normalise(re.sub(r"^\s*\d+\.\s*", "", line))
        if len(rule) >= min_chars and rule in answer:
            return True
    return False
