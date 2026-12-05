"""End-to-end fault tests against the running Docker Compose stack.

Each scenario streams synthetic sessions in real time, injects one fault, lets the system
recover and drain, then checks what must hold. Every scenario also checks the job-outcome
identity on ns:windows for its time span:

    jobs added = acked + stale + lost + dead-lettered + pending + lag

    python scripts/fault_test.py                      # all scenarios
    python scripts/fault_test.py --only postgres_outage

Scenarios: packet_faults, worker_kill, redis_restart, ingest_restart, postgres_outage.
Results: benchmarks/results/faults/<scenario>.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from redis import Redis
from redis.exceptions import RedisError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_test import parse_replayer_summary
from measure_latency import compose, counters, drained, live_workers
from sysinfo import docker_info, host_info

from neurostream_common import keys
from neurostream_common.codec import decode_prediction

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "benchmarks" / "results" / "faults"
STREAMS, SECONDS, WORKERS = 20, 60, 2
FAULT_AT_S = 20


def database_url() -> str:
    url = os.environ.get("DATABASE_URL", "")
    env = REPO / ".env"
    if not url and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("DATABASE_URL="):
                url = line.split("=", 1)[1].strip()
    return url.replace("postgresql+psycopg://", "postgresql://")


def start_generators(streams: int, seconds: float, extra: list[str]) -> list[subprocess.Popen[str]]:
    env = {**os.environ, "MSYS_NO_PATHCONV": "1"}
    procs = []
    for shard, start in enumerate(range(0, streams, 10)):
        n = min(10, streams - start)
        cmd = [
            "docker", "compose", "run", "--rm", "replayer", "--url",
            "ws://ingest:8001/ws/device", "--synthetic", str(n), "--speed", "1",
            "--max-seconds", str(seconds), "--seed", str(1000 * shard), *extra,
        ]  # fmt: skip
        procs.append(subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, text=True))
    return procs


def finish_generators(procs: list[subprocess.Popen[str]]) -> list[dict[str, Any]]:
    sessions: list[dict[str, Any]] = []
    for p in procs:
        out, _ = p.communicate(timeout=600)
        sessions += parse_replayer_summary(out)
    return sessions


def redis_up(r: Any, timeout: float = 60) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if r.ping():
                return
        except RedisError:
            pass
        time.sleep(0.5)
    raise RuntimeError("Redis did not come back")


def predictions_for(r: Any, start_id: str, session_ids: set[str]) -> list[Any]:
    preds = [decode_prediction(f) for _, f in r.xrange(keys.PREDICTIONS_STREAM, min=f"({start_id}")]
    return [p for p in preds if p.session_id in session_ids]


def gaps_per_session(preds: list[Any]) -> dict[str, list[tuple[int, int]]]:
    """(last sample before, first sample after) for every jump > one 80-sample step."""
    by: dict[str, list[int]] = {}
    for p in preds:
        by.setdefault(p.session_id, []).append(p.window_end_sample)
    gaps = {}
    for sid, samples in by.items():
        s = sorted(set(samples))
        g = [(a, b) for a, b in pairwise(s) if b - a != 80]
        if g:
            gaps[sid] = g
    return gaps


def run_scenario(
    name: str,
    r: Any,
    extra_args: list[str],
    fault: Callable[[], dict[str, Any]] | None,
) -> dict[str, Any]:
    compose("up", "-d", "--wait", "--scale", f"worker={WORKERS}")
    time.sleep(6)
    before = counters(r)
    last = r.xrevrange(keys.PREDICTIONS_STREAM, count=1)
    start_id = last[0][0].decode() if last else "0-0"
    print(f"[{name}] streaming {STREAMS} sessions for {SECONDS} s", flush=True)
    t0 = time.monotonic()
    procs = start_generators(STREAMS, SECONDS, extra_args)
    fault_info: dict[str, Any] = {}
    if fault is not None:
        time.sleep(max(0.0, FAULT_AT_S - (time.monotonic() - t0)))
        fault_info = fault()
    sessions = finish_generators(procs)
    redis_up(r)
    deadline = time.monotonic() + 120
    while not drained(r) and time.monotonic() < deadline:
        time.sleep(0.5)
    time.sleep(2)
    after = counters(r)
    delta = {k: after.get(k, 0) - before.get(k, 0) for k in after}
    group = next(g for g in r.xinfo_groups(keys.WINDOWS_STREAM) if g["name"] == b"workers")
    outcomes = {
        "added": delta["entries_added"],
        "acked": delta.get("acked", 0),
        "stale": delta.get("stale", 0),
        "lost": delta.get("lost_trimmed_undelivered", 0) + delta.get("lost_trimmed_pending", 0),
        "dead_lettered": delta.get("dead_lettered", 0),
        "pending": int(group["pending"]),
        "lag": int(group["lag"] or 0),
    }
    session_ids = {s["session_id"] for s in sessions}
    preds = predictions_for(r, start_id, session_ids)
    ingest: dict[str, int] = {}
    for sid in session_ids:
        m = r.hgetall(keys.ingest_metrics(sid))
        for k, v in m.items():
            ingest[k.decode()] = ingest.get(k.decode(), 0) + int(v)
    gen = {
        k: sum(s.get(k, 0) for s in sessions)
        for k in sessions[0]
        if isinstance(sessions[0][k], int)
    }
    return {
        "scenario": name,
        "config": {
            "streams": STREAMS,
            "seconds": SECONDS,
            "workers": WORKERS,
            "fault_at_s": FAULT_AT_S,
        },
        "machine": {"host": host_info(), "docker": docker_info()},
        "fault": fault_info,
        "generator": gen,
        "ingest": ingest,
        "outcomes": outcomes,
        "conserved": outcomes["added"] == sum(v for k, v in outcomes.items() if k != "added"),
        "reclaimed": delta.get("reclaimed", 0),
        "predictions": len(preds),
        "unique_windows": len({p.window_id for p in preds}),
        "gaps": gaps_per_session(preds),
        "last_window_end_sample": {
            sid: max((p.window_end_sample for p in preds if p.session_id == sid), default=-1)
            for sid in session_ids
        },
        "session_ids": sorted(session_ids),
    }


# ---- scenarios -------------------------------------------------------------------------


def packet_faults(r: Any) -> dict[str, Any]:
    res = run_scenario(
        "packet_faults", r,
        ["--drop-prob", "0.02", "--duplicate-prob", "0.02", "--reorder-prob", "0.01",
         "--jitter-ms", "20"],
        None,
    )  # fmt: skip
    g, i = res["generator"], res["ingest"]
    res["checks"] = {
        # Ingest's counters against exactly what the replayer injected. Policy reminder:
        # no reorder buffer, so a packet arriving after its gap was declared is "late" and
        # discarded (counted, never silently lost).
        "received = sent + duplicated": i.get("received", 0) == g["sent"] + g["duplicated"],
        "duplicates detected = duplicated": i.get("duplicates", 0) == g["duplicated"],
        "accepted = sent - late": i.get("accepted", 0) == g["sent"] - i.get("late", 0),
        "late = reordered (except one sent last)": i.get("late", 0)
        == g["reordered"] - g["reordered_sent_last"],
        "never-received = dropped (except undetectable final drops)": i.get("missing_packets", 0)
        - i.get("late", 0)
        == g["dropped"] - g["dropped_after_last_sent"],
    }
    return res


def consumer_pending(r: Any, container_id: str) -> tuple[str, int]:
    """Pending jobs held by the worker running in this container. Consumer names are
    ``<hostname>-<pid>`` and a container's hostname is its short id."""
    for c in r.xinfo_consumers(keys.WINDOWS_STREAM, keys.WORKER_GROUP):
        name = c["name"].decode()
        if name.startswith(container_id[:12]):
            return name, int(c["pending"])
    return "", 0


def worker_kill(r: Any) -> dict[str, Any]:
    """Kill a worker *while it holds unacknowledged jobs*. A batch takes ~2 ms, so a kill at
    a random moment almost always hits an idle worker and proves nothing. Instead: freeze
    the worker (``docker pause``, i.e. SIGSTOP), check whether it holds jobs, and if not,
    let it run a few ms and try again. Once it holds jobs, kill it frozen: exactly a crash
    between reading a batch and acknowledging it."""

    def fault() -> dict[str, Any]:
        victim = subprocess.run(
            ["docker", "compose", "ps", "-q", "worker"], cwd=REPO, capture_output=True, text=True
        ).stdout.split()[0]
        t, attempts, held, consumer = time.monotonic(), 0, 0, ""
        while time.monotonic() - t < 30:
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
            "at_s": FAULT_AT_S,
            "pause_attempts": attempts,
            "jobs_held_when_killed": held,
        }

    res = run_scenario("worker_kill", r, [], fault)
    o, held = res["outcomes"], res["fault"]["jobs_held_when_killed"]
    res["checks"] = {
        "victim held unacknowledged jobs when killed": held > 0,
        "survivor reclaimed them (reclaimed > 0)": res["reclaimed"] > 0,
        "reclaimed >= jobs the victim held": res["reclaimed"] >= held,
        "no job lost": o["lost"] == 0,
        "every job resolved": o["pending"] + o["lag"] == 0,
        "every window predicted (no gaps in any session)": not res["gaps"] and o["stale"] == 0,
    }
    return res


def redis_restart(r: Any) -> dict[str, Any]:
    def fault() -> dict[str, Any]:
        t = time.monotonic()
        compose("restart", "redis")
        redis_up(r)
        return {"restart_s": round(time.monotonic() - t, 1), "at_s": FAULT_AT_S}

    res = run_scenario("redis_restart", r, [], fault)
    # In each session's own sample numbers (160 Hz from its start), not wall clocks.
    after_restart = round((FAULT_AT_S + res["fault"]["restart_s"] + 5) * 160)
    res["checks"] = {
        "all workers back": live_workers(r) == WORKERS,
        "every session predicted again after the restart": all(
            v > after_restart for v in res["last_window_end_sample"].values()
        ),
        "every job resolved": res["outcomes"]["pending"] + res["outcomes"]["lag"] == 0,
    }
    return res


def recovery_summary(res: dict[str, Any]) -> dict[str, float]:
    """How long the outage cost each session, in seconds, from what was recorded:
    offline = packets that came due while disconnected x 0.1 s per packet; prediction gap
    = jump in window end between the last prediction before and the first after
    (sample numbers at 160 Hz, so independent of any clock)."""
    n = len(res["session_ids"])
    jumps = sorted((b - a) / 160 for g in res["gaps"].values() for a, b in g)
    return {
        "offline_s_per_session": round(res["generator"]["lost_while_disconnected"] / n * 0.1, 2),
        "connection_errors_per_session": round(res["generator"]["connection_errors"] / n, 1),
        "prediction_gap_s_median": round(float(np.median(jumps)), 2) if jumps else 0.0,
        "prediction_gap_s_max": round(max(jumps), 2) if jumps else 0.0,
    }


def ingest_restart(r: Any) -> dict[str, Any]:
    def fault() -> dict[str, Any]:
        t = time.monotonic()
        compose("restart", "ingest")
        return {"restart_s": round(time.monotonic() - t, 1), "at_s": FAULT_AT_S}

    res = run_scenario("ingest_restart", r, [], fault)
    gaps = res["gaps"]
    res["recovery"] = recovery_summary(res)
    res["checks"] = {
        "every session resumed (exactly one gap each)": len(gaps) == STREAMS
        and all(len(g) == 1 for g in gaps.values()),
        "no job lost": res["outcomes"]["lost"] == 0,
    }
    return res


def postgres_outage(r: Any) -> dict[str, Any]:
    outage_s = 30

    def fault() -> dict[str, Any]:
        compose("stop", "postgres")
        time.sleep(outage_s)
        backlog: dict[str, Any] = next(
            (g for g in r.xinfo_groups(keys.PREDICTIONS_STREAM) if g["name"] == b"api"), {}
        )
        compose("start", "postgres")
        return {
            "outage_s": outage_s,
            "at_s": FAULT_AT_S,
            "predictions_waiting_in_redis_at_end_of_outage": int(backlog.get("lag") or 0)
            + int(backlog.get("pending") or 0),
        }

    res = run_scenario("postgres_outage", r, [], fault)
    # Wait for the API to store the backlog, then compare Postgres with Redis per session.
    ids = res["session_ids"]
    expected: dict[str, set[int]] = {}
    for p in predictions_for(r, "0-0", set(ids)):
        expected.setdefault(p.session_id, set()).add(p.window_end_sample)
    deadline = time.monotonic() + 120
    with psycopg.connect(database_url(), autocommit=True) as conn:
        while True:
            rows = conn.execute(
                "SELECT session_id, array_agg(window_end_sample ORDER BY window_end_sample) "
                "FROM predictions WHERE session_id = ANY(%s) GROUP BY session_id",
                (ids,),
            ).fetchall()
            stored = {sid: list(samples) for sid, samples in rows}
            done = all(len(stored.get(s, [])) == len(expected.get(s, ())) for s in ids)
            if done or time.monotonic() > deadline:
                break
            time.sleep(1)
    missing = {s: len(expected.get(s, ())) - len(stored.get(s, [])) for s in ids}
    db_gaps = {s: [(a, b) for a, b in pairwise(v) if b - a != 80] for s, v in stored.items()}
    res["postgres"] = {
        "rows_stored": sum(len(v) for v in stored.values()),
        "predictions_in_redis": sum(len(v) for v in expected.values()),
        "missing_rows": sum(missing.values()),
        "sessions_with_gaps": sum(1 for g in db_gaps.values() if g),
    }
    res["checks"] = {
        "every prediction stored after the outage": res["postgres"]["missing_rows"] == 0,
        "no gaps in any session's stored windows": res["postgres"]["sessions_with_gaps"] == 0,
        "no job lost": res["outcomes"]["lost"] == 0,
    }
    return res


SCENARIOS: dict[str, Callable[[Any], dict[str, Any]]] = {
    "packet_faults": packet_faults,
    "worker_kill": worker_kill,
    "redis_restart": redis_restart,
    "ingest_restart": ingest_restart,
    "postgres_outage": postgres_outage,
}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--redis-url", default="redis://localhost:6379/0")
    p.add_argument("--only", nargs="*", choices=list(SCENARIOS))
    args = p.parse_args()
    r: Any = Redis.from_url(args.redis_url, socket_timeout=10)
    OUT.mkdir(parents=True, exist_ok=True)
    ok = True
    for name in args.only or list(SCENARIOS):
        res = SCENARIOS[name](r)
        res["checks"]["job totals balance"] = res["conserved"]
        (OUT / f"{name}.json").write_text(json.dumps(res, indent=1, default=str))
        o = res["outcomes"]
        print(
            f"[{name}] outcomes {o} reclaimed {res['reclaimed']} gaps-sessions {len(res['gaps'])}"
        )
        for check, passed in res["checks"].items():
            print(f"    {'PASS' if passed else 'FAIL'}  {check}")
            ok &= bool(passed)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
