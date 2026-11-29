"""Stopping background tasks reliably.

Found in Phase 7: on shutdown, the snapshot loop was cancelled, yet kept running forever
and the API's shutdown (and a test run) hung. The task's cancellation counter was set
(`Task.cancelling() == 1`) but no `CancelledError` ever reached the loop: a library call
inside it absorbed the cancellation and returned normally. It happened intermittently and
instrumenting it changed the timing enough to hide it, so the fix does not depend on which
call did it:

* every loop also checks ``cancel_requested()`` and exits once a stop was asked for, even
  if the exception itself was swallowed;
* ``stop_tasks`` bounds shutdown: it cancels, waits a few seconds, cancels again, and
  logs any task that still did not stop instead of hanging.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable

log = logging.getLogger("api.tasks")


def cancel_requested() -> bool:
    """True once someone has asked the current task to stop (Python 3.11+ keeps this count
    even when the CancelledError itself was absorbed by a library)."""
    task = asyncio.current_task()
    return task is not None and task.cancelling() > 0


async def stop_tasks(tasks: Iterable[asyncio.Task[object]], timeout_s: float = 5.0) -> None:
    pending = {t for t in tasks if not t.done()}
    for attempt in range(2):
        for t in pending:
            t.cancel()
        if not pending:
            return
        _, pending = await asyncio.wait(pending, timeout=timeout_s / 2)
        if pending and attempt == 0:
            log.warning("tasks ignored cancellation, cancelling again: %s", pending)
    for t in pending:
        log.error("task did not stop within %.0f s, leaving it: %s", timeout_s, t)
