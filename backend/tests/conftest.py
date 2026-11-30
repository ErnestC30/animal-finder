import pytest


@pytest.fixture
def anyio_backend() -> str:
    """Run @pytest.mark.anyio tests on asyncio only (the anyio plugin ships with anyio)."""
    return "asyncio"
