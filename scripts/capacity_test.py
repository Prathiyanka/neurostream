"""Worker-tier capacity: how fast W workers drain a backlog of window jobs.

Real-time load tests on a 4-core laptop cannot offer more than one worker can handle
without the load generator itself competing for CPU. This isolates the worker tier
(Redis + workers): with the workers stopped, preload N jobs straight into ns:windows,
start W workers, and time how fast they turn the backlog into predictions. The stale
check is switched off (backlog jobs are old by design).

    python scripts/capacity_test.py --workers 1 2 4 --jobs 4000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from redis import Redis

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_latency import compose, live_workers, pct
from sysinfo import ContainerSampler, docker_info, host_info

from neurostream_common import keys
from neurostream_common.channels import EEGMMIDB_CHANNELS, MOTOR_CHANNELS
from neurostream_common.codec import WindowJob, decode_prediction, encode_window_job
from neurostream_common.windowing import Window

REPO = Path(__file__).resolve().parents[1]


STAGING = keys.WINDOWS_STREAM + ":staging"


def preload(r: Any, n: int, session: str) -> None:
    """Build the backlog in a staging stream that already has the workers' consumer group,
    so it can be swapped in atomically once every worker is up and warm."""
    r.delete(STAGING)
    r.xgroup_create(STAGING, keys.WORKER_GROUP, id="0", mkstream=True)
    r.hset(keys.session_meta(session), mapping={"ch_names": json.dumps(EEGMMIDB_CHANNELS)})
    data = np.random.default_rng(0).normal(0, 10, (len(MOTOR_CHANNELS), 400)).astype(np.float32)
    pipe = r.pipeline(transaction=False)
    for i in range(n):
        w = Window(80 * i, data, np.zeros(400, np.int8), pad_samples=80)
        job = WindowJob(session, w, 160.0, 0.0, 0.0, ch_names=MOTOR_CHANNELS)
        pipe.xadd(STAGING, encode_window_job(job))
        if i % 200 == 199:
            pipe.execute()
    pipe.execute()


def run_one(r: Any, workers: int, n: int) -> dict[str, Any]:
    os.environ["STALE_AFTER_S"] = "0"  # backlog jobs are old by design
    compose("up", "-d", "--wait", "--scale", f"worker={workers}")
    time.sleep(6)  # heartbeats of removed workers expire
    deadline = time.monotonic() + 120
    while live_workers(r) != workers:  # all up and warmed up (first heartbeat follows warm-up)
        if time.monotonic() > deadline:
            sys.exit(f"expected {workers} live workers, see {live_workers(r)}")
        time.sleep(0.5)
    session = f"capacity-{workers}w-{int(time.time())}"
    preload(r, n, session)
    # Preloading grows Redis's append-only file fast, which triggers a background rewrite
    # (a fork and a full rewrite, ~1 core) at a random moment. Do it now, before timing.
    r.bgrewriteaof()
    while r.info("persistence")["aof_rewrite_in_progress"]:
        time.sleep(0.2)
    aof_rewrites_before = r.info("persistence")["aof_rewrites"]
    last = r.xrevrange(keys.PREDICTIONS_STREAM, count=1)
    start_id = last[0][0].decode() if last else "0-0"
    with ContainerSampler(interval_s=1.0) as res:
        r.rename(STAGING, keys.WINDOWS_STREAM)  # every worker sees the whole backlog at once
        t0 = time.monotonic()
        while True:
            groups = r.xinfo_groups(keys.WINDOWS_STREAM)
            g = next(g for g in groups if g["name"] == keys.WORKER_GROUP.encode())
            if (g["lag"] or 0) == 0 and g["pending"] == 0:
                break
            if time.monotonic() - t0 > 600:
                sys.exit("backlog not drained in 10 minutes")
            time.sleep(0.1)
    preds = [decode_prediction(f) for _, f in r.xrange(keys.PREDICTIONS_STREAM, min=f"({start_id}")]
    preds = [p for p in preds if p.session_id == session]
    ts = sorted(p.publish_ts for p in preds)
    # Steady part: skip the first 5% (workers starting at slightly different times).
    k = len(ts) // 20
    throughput = (len(ts) - 1 - k) / (ts[-1] - ts[k]) if len(ts) > k + 1 else float("nan")
    return {
        "config": {"workers": workers, "jobs": n, "channels": len(MOTOR_CHANNELS)},
        "machine": {"host": host_info(), "docker": docker_info()},
        "predicted": len(preds),
        "throughput_per_s": throughput,
        "worker_ms": pct([p.worker_ms for p in preds]),
        "inference_ms": pct([p.inference_ms for p in preds]),
        "batch_size_mean": float(np.mean([p.batch_size for p in preds])),
        "resources": res.summary(),
        # Must be 0: a rewrite during the drain would measure Redis, not the workers.
        "aof_rewrites_during_drain": r.info("persistence")["aof_rewrites"] - aof_rewrites_before,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--redis-url", default=os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
    p.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--jobs", type=int, default=4000)
    p.add_argument("--out", type=Path, default=REPO / "benchmarks" / "results" / "capacity")
    args = p.parse_args()
    r: Any = Redis.from_url(args.redis_url)  # Any: redis-py sync stubs return Awaitable unions
    args.out.mkdir(parents=True, exist_ok=True)
    for w in args.workers:
        res = run_one(r, w, args.jobs)
        print(
            f"{w} worker(s): {res['throughput_per_s']:.0f} jobs/s, {res['predicted']} predicted, "
            f"mean batch {res['batch_size_mean']:.1f}, worker CPU "
            f"{res['resources'].get('worker', {}).get('cpu_pct_mean')}%, redis CPU "
            f"{res['resources'].get('redis', {}).get('cpu_pct_mean')}%, "
            f"AOF rewrites during drain {res['aof_rewrites_during_drain']}",
            flush=True,
        )
        (args.out / f"drain_w{w}.json").write_text(json.dumps(res, indent=1))
    # Back to normal operation.
    os.environ["STALE_AFTER_S"] = "2"
    compose("up", "-d", "--wait", "--scale", "worker=1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
