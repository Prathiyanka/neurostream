"""Kill one worker of the running stack while it holds unacknowledged jobs, and print what
happened as JSON. Drives the worker_kill fault scenario (scripts/fault_test.py) and the
demo recorder (dashboard/scripts/record-demo.mjs). Kept light on imports so it starts fast:
during the demo recording, a heavy start-up stalled the browser for seconds.

    python scripts/kill_worker.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from redis import Redis

from neurostream_common import keys

REPO = Path(__file__).resolve().parents[1]


def consumer_pending(r: Any, container_id: str) -> tuple[str, int]:
    """Pending jobs held by the worker running in this container. Consumer names are
    ``<hostname>-<pid>`` and a container's hostname is its short id."""
    for c in r.xinfo_consumers(keys.WINDOWS_STREAM, keys.WORKER_GROUP):
        name = c["name"].decode()
        if name.startswith(container_id[:12]):
            return name, int(c["pending"])
    return "", 0


def kill_worker_holding_jobs(r: Any, timeout_s: float = 30) -> dict[str, Any]:
    """Kill a worker *while it holds unacknowledged jobs*. A batch takes ~2 ms, so a kill at
    a random moment almost always hits an idle worker and proves nothing. Instead: freeze
    the worker (``docker pause``, i.e. SIGSTOP), check whether it holds jobs, and if not,
    let it run a few ms and try again. Once it holds jobs, kill it frozen: exactly a crash
    between reading a batch and acknowledging it. Also used to record the demo GIF."""
    victim = subprocess.run(
        ["docker", "compose", "ps", "-q", "worker"], cwd=REPO, capture_output=True, text=True
    ).stdout.split()[0]
    t, attempts, held, consumer = time.monotonic(), 0, 0, ""
    while time.monotonic() - t < timeout_s:
        attempts += 1
        subprocess.run(["docker", "pause", victim], capture_output=True)
        consumer, held = consumer_pending(r, victim)
        if held > 0:
            break
        subprocess.run(["docker", "unpause", victim], capture_output=True)
        time.sleep(0.003 * (attempts % 7))  # vary the phase against the 0.5 s window step
    subprocess.run(["docker", "kill", victim], capture_output=True)
    return {
        "killed": victim[:12],
        "consumer": consumer,
        "pause_attempts": attempts,
        "jobs_held_when_killed": held,
    }


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "redis://localhost:6379/0"
    print(json.dumps(kill_worker_holding_jobs(Redis.from_url(url, socket_timeout=10))))
