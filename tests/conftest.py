"""Pytest session fixtures enforcing offline execution in CI."""

from __future__ import annotations

import os
import socket
from collections.abc import Iterator
from typing import Any

import pytest


@pytest.fixture(autouse=True, scope="session")
def _block_network_in_ci() -> Iterator[None]:
    """Fail fast if any test attempts outbound network I/O when CI/offline is set."""
    if not (os.environ.get("CI") or os.environ.get("SDM_OFFLINE_TESTS")):
        yield
        return

    original_create_connection = socket.create_connection

    def _forbidden_connection(*args: Any, **kwargs: Any) -> socket.socket:
        raise RuntimeError(
            "Outbound network access is disabled in CI/offline tests; "
            "mock external model or webpage downloads."
        )

    socket.create_connection = _forbidden_connection
    try:
        yield
    finally:
        socket.create_connection = original_create_connection
