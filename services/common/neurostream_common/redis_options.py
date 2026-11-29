"""Connection settings every service passes to its Redis client.

Found the hard way: after the laptop slept, Docker's VM was suspended and a worker's
Redis connection died silently. The worker was blocked in `XREAD BLOCK 1000` on that
socket and, with no socket timeout, waited forever: alive, unhealthy, doing nothing.

* ``socket_timeout``: a read that takes longer than any blocking command we issue means
  the connection is dead. redis-py then raises, drops the connection, and the caller's
  retry loop reconnects.
* TCP keepalive: detects a dead peer (~25 s) even on connections that legitimately wait a
  long time for data, such as a pub/sub subscription, where a read timeout cannot be used.
"""

from __future__ import annotations

import socket
from typing import Any

KEEPALIVE_IDLE_S, KEEPALIVE_INTERVAL_S, KEEPALIVE_COUNT = 10, 5, 3


def _keepalive_options() -> dict[int, int]:
    opts: dict[int, int] = {}
    for name, value in (
        ("TCP_KEEPIDLE", KEEPALIVE_IDLE_S),  # Linux (the containers)
        ("TCP_KEEPINTVL", KEEPALIVE_INTERVAL_S),
        ("TCP_KEEPCNT", KEEPALIVE_COUNT),
    ):
        if hasattr(socket, name):
            opts[getattr(socket, name)] = value
    return opts


def redis_options(longest_block_s: float | None = 1.0) -> dict[str, Any]:
    """Keyword arguments for ``Redis.from_url``.

    ``longest_block_s``: the longest blocking read this client issues (e.g. 1.0 for
    ``XREAD BLOCK 1000``). ``None`` for clients that wait indefinitely (pub/sub): no read
    timeout, keepalive only."""
    opts: dict[str, Any] = {
        "socket_connect_timeout": 5,
        "socket_keepalive": True,
        "socket_keepalive_options": _keepalive_options(),
        "health_check_interval": 15,
    }
    if longest_block_s is not None:
        opts["socket_timeout"] = longest_block_s + 5
    return opts
