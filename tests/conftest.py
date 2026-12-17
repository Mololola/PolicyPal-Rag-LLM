import pytest

from app.routers import agent, ask


@pytest.fixture(autouse=True)
def fresh_rate_limits():
    """Every test starts with an empty request count, so tests don't hit each other's rate limit."""
    ask.rate_limit.hits.clear()
    agent.rate_limit.hits.clear()
