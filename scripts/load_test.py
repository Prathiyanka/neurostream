"""Load test the running Docker Compose stack: N concurrent streams, W workers.

Streams synthetic 64-channel sessions (compute cost does not depend on the signal, and CI
has no dataset) through replayer -> ingest -> Redis -> workers, while sampling queue depth
and each container's CPU/memory. Writes one JSON per run with the machine it ran on.

    python scripts/load_test.py --streams 50 --workers 1 --seconds 60
    python scripts/load_test.py --streams 50 --workers 4 --seconds 60 --speed 4  # capacity
    python scripts/load_test.py --summarize benchmarks/results/load

Throughput is measured as predictions per second over the steady part of the run; the
offered load is 2 windows/s per stream x speed. When workers cannot keep up, jobs wait,
age past STALE_AFTER_S (2 s) and are skipped as stale: then throughput < offered load and
`stale` > 0. Every job is accounted for (see the conservation check in the output).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from redis import Redis

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_latency import compose, counters, drained, live_workers, pct
from sysinfo import ContainerSampler, docker_info, host_info

from neurostream_common import keys
from neurostream_common.codec import decode_prediction

REPO = Path(__file__).resolve().parents[1]
FIELDS = ("latency_ms", "queue_ms", "worker_ms", "inference_ms")


class QueueSampler:
    """Queue depth (jobs waiting + being processed) every 0.25 s."""

    def __init__(self, r: Any) -> None:
        self.r = r
        self.depths: list[int] = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def __enter__(self) -> QueueSampler:
        self._t.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._t.join(5)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                g = next(
                    g
                    for g in self.r.xinfo_groups(keys.WINDOWS_STREAM)
                    if g["name"] == keys.WORKER_GROUP.encode()
                )
                self.depths.append(int(g["lag"] or 0) + int(g["pending"]))
            except Exception:  # stream not there yet
                pass
            self._stop.wait(0.25)


def parse_replayer_summary(out: str) -> list[dict[str, Any]]:
    """The per-session stats the replayer prints when it finishes: the JSON array at the
    end of its output (log lines before it can contain brackets too)."""
    start = out.rfind("\n[")
    start = 0 if start < 0 and out.lstrip().startswith("[") else start
    if start < 0:
        return []
    data: list[dict[str, Any]] = json.loads(out[start:])
    return data


STREAMS_PER_GENERATOR = 10  # one replayer process cannot encode 50 streams in real time


def generate_load(args: argparse.Namespace) -> dict[str, int]:
    """Run the replayer in parallel containers of up to 10 streams each and return the
    summed replayer stats. (A single process streaming 50 sessions ran at 117% CPU and
    fell behind schedule: the load generator, not the system, was the bottleneck.)"""
    env = {**os.environ, "MSYS_NO_PATHCONV": "1"}
    procs = []
    remaining, shard = args.streams, 0
    while remaining > 0:
        n = min(STREAMS_PER_GENERATOR, remaining)
        cmd = [
            "docker", "compose", "run", "--rm", "replayer", "--url",
            "ws://ingest:8001/ws/device", "--synthetic", str(n), "--speed", str(args.speed),
            "--max-seconds", str(args.seconds * args.speed), "--seed", str(1000 * shard),
        ]  # fmt: skip
        procs.append(subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, text=True))
        remaining -= n
        shard += 1
    totals: dict[str, int] = {}
    for proc in procs:
        out, _ = proc.communicate()
        for session in parse_replayer_summary(out):
            for k, v in session.items():
                if isinstance(v, int):
                    totals[k] = totals.get(k, 0) + v
    totals["generators"] = len(procs)
    return totals


def redis_usage(
    r: Any, cmd_before: dict[str, Any], aof_before: int, seconds: float
) -> dict[str, Any]:
    """Where Redis spent its time during the run (commandstats delta), its memory, and how
    many append-only-file rewrites the run caused."""
    after = r.info("commandstats")
    per_cmd = {}
    for name, st in after.items():
        usec = st["usec"] - cmd_before.get(name, {}).get("usec", 0)
        calls = st["calls"] - cmd_before.get(name, {}).get("calls", 0)
        if calls > 0:
            per_cmd[name.removeprefix("cmdstat_")] = {
                "calls": calls,
                "usec_per_call": round(usec / calls, 1),
                "share_of_one_core_pct": round(100 * usec / 1e6 / seconds, 1),
            }
    top = dict(sorted(per_cmd.items(), key=lambda kv: -kv[1]["share_of_one_core_pct"])[:8])
    mem = r.info("memory")
    return {
        "used_memory_mib": round(mem["used_memory"] / 2**20, 1),
        "aof_rewrites_during_run": r.info("persistence").get("aof_rewrites", 0) - aof_before,
        "commands": top,
    }


def wait_workers(r: Any, n: int, timeout: float = 90) -> None:
    deadline = time.monotonic() + timeout
    while live_workers(r) != n:
        if time.monotonic() > deadline:
            sys.exit(f"expected {n} live workers, see {live_workers(r)}")
        time.sleep(0.5)


def run(args: argparse.Namespace) -> dict[str, Any]:
    r: Any = Redis.from_url(args.redis_url)  # Any: redis-py sync stubs return Awaitable unions
    compose("up", "-d", "--wait", "--scale", f"worker={args.workers}")
    # Heartbeat keys outlive a removed worker by up to 5 s: wait for the set to settle.
    time.sleep(6)
    wait_workers(r, args.workers)
    before = counters(r)
    cmd_before = r.info("commandstats")
    aof_before = r.info("persistence").get("aof_rewrites", 0)
    last = r.xrevrange(keys.PREDICTIONS_STREAM, count=1)
    start_id = last[0][0].decode() if last else "0-0"
    offered = 2.0 * args.streams * args.speed
    print(
        f"{args.streams} streams x {args.speed:g} speed ({offered:g} windows/s offered), "
        f"{args.workers} worker(s), {args.seconds:g} s ...",
        flush=True,
    )
    t0 = time.monotonic()
    with ContainerSampler() as res, QueueSampler(r) as queue:
        stats = generate_load(args)
        stream_s = time.monotonic() - t0
        deadline = time.monotonic() + 60
        while not drained(r) and time.monotonic() < deadline:
            time.sleep(0.2)
    time.sleep(0.5)
    after = counters(r)
    redis_stats = redis_usage(r, cmd_before, aof_before, stream_s)
    preds = [decode_prediction(f) for _, f in r.xrange(keys.PREDICTIONS_STREAM, min=f"({start_id}")]
    delta = {k: after.get(k, 0) - before.get(k, 0) for k in after}
    group = next(g for g in r.xinfo_groups(keys.WINDOWS_STREAM) if g["name"] == b"workers")

    # Steady state: skip the first and last 5 s (ramp up, drain).
    ts = np.array([p.publish_ts for p in preds]) if preds else np.array([0.0])
    lo, hi = ts.min() + 5, ts.max() - 5
    steady = [p for p in preds if lo <= p.publish_ts <= hi]
    throughput = len(steady) / (hi - lo) if hi > lo else float("nan")
    outcomes = {
        "added": delta["entries_added"],
        "acked": delta.get("acked", 0),
        "stale": delta.get("stale", 0),
        "lost": delta.get("lost_trimmed_undelivered", 0) + delta.get("lost_trimmed_pending", 0),
        "dead_lettered": delta.get("dead_lettered", 0),
        "pending": int(group["pending"]),
        "lag": int(group["lag"] or 0),
    }
    accounted = sum(v for k, v in outcomes.items() if k != "added")
    return {
        "config": {
            "streams": args.streams,
            "workers": args.workers,
            "seconds": args.seconds,
            "speed": args.speed,
            "offered_windows_per_s": offered,
            "signal": "synthetic, 64 channels, 160 Hz, 16-sample packets",
        },
        "machine": {"host": host_info(), "docker": docker_info()},
        "stream_seconds": round(stream_s, 1),
        # Did the generators keep up? packets sent vs. what real time would need.
        "generator": {
            **stats,
            "packets_expected": int(args.streams * args.seconds * args.speed * 160 / 16),
        },
        "throughput_per_s": throughput,
        "predictions": len(preds),
        "outcomes": outcomes,
        "conserved": outcomes["added"] == accounted,
        "reclaimed": delta.get("reclaimed", 0),
        "latency": {f: pct([getattr(p, f) for p in steady or preds]) for f in FIELDS},
        "batch_size_mean": float(np.mean([p.batch_size for p in preds])) if preds else None,
        "queue_depth": {
            "max": max(queue.depths, default=0),
            "p95": float(np.percentile(queue.depths, 95)) if queue.depths else 0.0,
        },
        "resources": res.summary(),
        "redis": redis_stats,
    }


def summarize(directory: Path) -> str:
    rows = [
        "| Streams | Speed | Workers | Offered /s | Throughput /s | Stale | Lost | p50 | p95 | p99 "
        "| Queue max | Worker CPU | Ingest CPU | Redis CPU | Replayer CPU |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    files = sorted(directory.glob("*.json"))
    data = [json.loads(f.read_text()) for f in files]
    data.sort(key=lambda d: (d["config"]["speed"], d["config"]["streams"], d["config"]["workers"]))
    for d in data:
        c, lat, o, res = d["config"], d["latency"]["latency_ms"], d["outcomes"], d["resources"]

        def cpu(svc: str, res: dict[str, Any] = res) -> str:
            return f"{res[svc]['cpu_pct_mean']:.0f}%" if svc in res else "n/a"

        rows.append(
            f"| {c['streams']} | {c['speed']:g}x | {c['workers']} | {c['offered_windows_per_s']:g} "
            f"| {d['throughput_per_s']:.1f} | {o['stale']} | {o['lost']} | {lat['p50']:.1f} ms "
            f"| {lat['p95']:.1f} ms | {lat['p99']:.1f} ms | {d['queue_depth']['max']} "
            f"| {cpu('worker')} | {cpu('ingest')} | {cpu('redis')} | {cpu('replayer')} |"
        )
    return "\n".join(rows)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--redis-url", default=os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
    p.add_argument("--streams", type=int, default=10)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seconds", type=float, default=60.0, help="wall-clock streaming time")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--out", type=Path, default=REPO / "benchmarks" / "results" / "load")
    p.add_argument("--tag", default="")
    p.add_argument("--summarize", type=Path, default=None)
    args = p.parse_args()
    if args.summarize:
        print(summarize(args.summarize))
        return 0
    result = run(args)
    o, lat = result["outcomes"], result["latency"]["latency_ms"]
    print(
        f"throughput {result['throughput_per_s']:.1f}/s, stale {o['stale']}, lost {o['lost']}, "
        f"p50 {lat['p50']:.1f} p95 {lat['p95']:.1f} p99 {lat['p99']:.1f} ms, "
        f"queue max {result['queue_depth']['max']}, conserved {result['conserved']}"
    )
    print({k: v["cpu_pct_mean"] for k, v in result["resources"].items()})
    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    name = f"s{args.streams}_x{args.speed:g}_w{args.workers}{tag}.json"
    (args.out / name).write_text(json.dumps(result, indent=1))
    print(f"wrote {(args.out / name).relative_to(REPO)}")
    return 0 if result["conserved"] else 1


if __name__ == "__main__":
    sys.exit(main())
