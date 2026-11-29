"""Background tasks must stop even when a library swallows their cancellation."""

from __future__ import annotations

import asyncio
import contextlib
import time

from api.tasks import cancel_requested, stop_tasks


async def swallowing_call() -> None:
    """Stands in for the library call that absorbed a CancelledError and returned normally."""
    with contextlib.suppress(asyncio.CancelledError):
        await asyncio.sleep(0.05)


async def test_a_loop_stops_even_if_its_cancellation_was_swallowed() -> None:
    iterations = 0

    async def loop() -> None:
        nonlocal iterations
        while not cancel_requested():
            iterations += 1
            await swallowing_call()

    task = asyncio.create_task(loop())
    await asyncio.sleep(0.02)  # inside swallowing_call when the cancel arrives
    task.cancel()
    await asyncio.wait_for(task, 1)  # a plain `while True` loop would never finish
    assert task.done() and iterations == 1


async def test_stop_tasks_never_hangs_on_a_task_that_ignores_cancellation() -> None:
    async def stubborn() -> None:
        for _ in range(8):  # ignores cancellation for ~0.8 s
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(0.1)

    async def polite() -> None:
        await asyncio.sleep(10)

    tasks = [asyncio.create_task(stubborn()), asyncio.create_task(polite())]
    await asyncio.sleep(0)
    t0 = time.perf_counter()
    await stop_tasks(tasks, timeout_s=0.4)
    assert time.perf_counter() - t0 < 1.0  # bounded, instead of waiting ~10 s
    assert tasks[1].cancelled()
    tasks[0].cancel()
