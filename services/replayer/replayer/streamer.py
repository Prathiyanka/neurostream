"""Streams one recording to ingest over WebSocket at its true sampling rate.

Timing uses an *absolute schedule*: packet k is due at ``t0 + k * period``. Sleeping a
fixed ``period`` after each send would let every late wake-up (asyncio timers on Windows
have ~15 ms granularity) add up into drift. With an absolute schedule, lateness never
accumulates and jitter doesn't compound.

Like a real headset, the replayer doesn't buffer while disconnected: packets that came
due during an outage are lost, and the stream resumes at the current time. Ingest then
sees a sequence gap.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import random
import time
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed, InvalidHandshake

from replayer.faults import FaultConfig, FaultInjector
from replayer.recording import Recording

log = logging.getLogger("replayer")


class Connection(Protocol):
    async def send(self, message: str) -> None: ...
    async def recv(self) -> str | bytes: ...
    async def close(self) -> None: ...


Connector = Callable[[str], Awaitable[Connection]]


async def default_connector(url: str) -> Connection:
    # No per-message deflate: measured ~760 us of CPU per packet (compress + decompress),
    # which made both the load generator and ingest CPU-bound in load tests. EEG JSON does
    # compress well, so this trades bandwidth for CPU: right on a LAN, worth revisiting for
    # a remote device on a slow link.
    return await ws_connect(url, max_size=4 * 1024 * 1024, open_timeout=5, compression=None)


@dataclass(frozen=True)
class SessionConfig:
    url: str
    session_id: str
    chunk_size: int = 16
    speed: float = 1.0
    loop: bool = False  # restart the recording when it ends (seq keeps increasing)
    max_seconds: float | None = None  # stop after this much recording time
    send_truth: bool = True
    faults: FaultConfig = field(default_factory=FaultConfig)
    max_connect_attempts: int | None = None  # None == retry forever
    # Cap on the wait between connection attempts. Low, because a device that is offline
    # loses every packet that comes due (it does not buffer), so each second of waiting
    # after the server is back is a second of lost signal. Lowering the cap from 2 s to
    # 0.5 s cut the time offline after an ingest restart from 6.5 s to 4.9 s per session
    # (docs/BENCHMARKS.md); most of what remains is ingest's own startup.
    reconnect_max_backoff_s: float = 0.5


@dataclass
class StreamStats:
    session_id: str
    packets_total: int = 0  # packets the recording was cut into (seq 0..total-1)
    sent: int = 0  # unique packets put on the wire
    dropped: int = 0  # dropped by fault injection
    # Drops after the last in-order packet: no later packet reveals them, so ingest cannot
    # detect them as a gap. Lets fault tests check ingest's counters exactly.
    dropped_after_last_sent: int = 0
    # A reordered packet still held at the end is sent last, so it arrives in order.
    reordered_sent_last: int = 0
    duplicated: int = 0
    reordered: int = 0
    disconnects: int = 0  # injected disconnects
    connection_errors: int = 0  # unexpected send/connect failures
    lost_while_disconnected: int = 0
    errors_from_ingest: int = 0


def build_packet(
    rec: Recording, session_id: str, seq: int, chunk: int, start_wall: float, send_truth: bool
) -> dict[str, Any]:
    per_rec = rec.n_samples // chunk
    i = seq % per_rec
    sl = slice(i * chunk, (i + 1) * chunk)
    msg: dict[str, Any] = {
        "type": "data",
        "session_id": session_id,
        "seq": seq,
        "timestamp": start_wall + seq * chunk / rec.sfreq,
        # 3 decimals of a microvolt is far below the recording's resolution and roughly
        # halves the JSON size compared with full float repr.
        "samples": np.round(rec.data[:, sl].astype(np.float64), 3).tolist(),
    }
    if send_truth:
        msg["truth"] = {"labels": rec.labels[sl].tolist()}
    return msg


class PacketEncoder:
    """JSON text of data packets, with each chunk's samples encoded once.

    Load tests showed the replayer, not the system, using the most CPU: rounding and
    JSON-encoding 64 x 16 floats for every packet, 500 times a second, while the recording
    repeats. The samples (and truth labels) of chunk i never change, so their JSON is cached;
    only seq and timestamp are written per packet. The output parses to exactly what
    ``build_packet`` builds (tested)."""

    def __init__(self, rec: Recording, session_id: str, chunk: int, send_truth: bool) -> None:
        self.rec, self.session_id, self.chunk, self.send_truth = rec, session_id, chunk, send_truth
        self._chunks: dict[int, str] = {}

    def encode(self, seq: int, start_wall: float) -> str:
        i = seq % (self.rec.n_samples // self.chunk)
        body = self._chunks.get(i)
        if body is None:
            sl = slice(i * self.chunk, (i + 1) * self.chunk)
            body = '"samples":' + json.dumps(
                np.round(self.rec.data[:, sl].astype(np.float64), 3).tolist()
            )
            if self.send_truth:
                body += ',"truth":' + json.dumps({"labels": self.rec.labels[sl].tolist()})
            self._chunks[i] = body
        timestamp = start_wall + seq * self.chunk / self.rec.sfreq
        head = json.dumps(
            {"type": "data", "session_id": self.session_id, "seq": seq, "timestamp": timestamp}
        )
        return head[:-1] + "," + body + "}"


def hello_message(rec: Recording, cfg: SessionConfig, next_seq: int = 0) -> str:
    return json.dumps(
        {
            "type": "hello",
            "session_id": cfg.session_id,
            "sfreq": rec.sfreq,
            "ch_names": rec.ch_names,
            "chunk_size": cfg.chunk_size,
            "units": "uV",
            "subject": rec.subject,
            "next_seq": next_seq,
        }
    )


async def _drain_replies(conn: Connection, stats: StreamStats) -> None:
    """Read (and log) error replies so they never pile up in the client buffer."""
    try:
        while True:
            reply = await conn.recv()
            stats.errors_from_ingest += 1
            log.warning(
                "ingest error", extra={"session_id": stats.session_id, "reply": str(reply)[:300]}
            )
    except (ConnectionClosed, OSError, asyncio.CancelledError):
        return


def backoff_delays(max_s: float, rng: random.Random, first_s: float = 0.05) -> Iterator[float]:
    """Waits between connection attempts: exponential from ``first_s``, capped at
    ``max_s``, each drawn from [b/2, b] ("equal jitter") so that many devices dropped at
    the same moment (e.g. by an ingest restart) do not all retry in lockstep."""
    b = first_s
    while True:
        yield rng.uniform(b / 2, b)
        b = min(b * 2, max_s)


class SessionStreamer:
    def __init__(
        self, cfg: SessionConfig, rec: Recording, connector: Connector = default_connector
    ):
        if cfg.chunk_size < 1 or cfg.speed <= 0:
            raise ValueError("chunk_size must be >= 1 and speed > 0")
        self.cfg, self.rec, self.connector = cfg, rec, connector
        self.stats = StreamStats(cfg.session_id)
        self._injector = FaultInjector(cfg.faults)
        self._conn: Connection | None = None
        self._reader: asyncio.Task[None] | None = None
        self._stop_requested = False
        self._rng = random.Random()  # backoff jitter only; faults have their own seed

    def stop(self) -> None:
        """Ask a running session to end early. It finishes the packet in progress, sends
        `end` (so ingest closes the session cleanly, as for a normal finish) and returns."""
        self._stop_requested = True

    def _total_packets(self) -> int:
        per_rec = self.rec.n_samples // self.cfg.chunk_size
        if per_rec == 0:
            raise ValueError("recording shorter than one chunk")
        limit = math.inf if self.cfg.loop else per_rec
        if self.cfg.max_seconds is not None:
            limit = min(
                limit, math.ceil(self.cfg.max_seconds * self.rec.sfreq / self.cfg.chunk_size)
            )
        if limit == math.inf:
            return 2**62  # effectively forever
        return int(limit)

    async def _connect(self, next_seq: int = 0) -> None:
        attempts = 0
        delays = backoff_delays(self.cfg.reconnect_max_backoff_s, self._rng)
        while True:
            attempts += 1
            try:
                conn = await self.connector(self.cfg.url)
                await conn.send(hello_message(self.rec, self.cfg, next_seq))
                self._conn = conn
                self._reader = asyncio.create_task(_drain_replies(conn, self.stats))
                log.info("connected", extra={"session_id": self.cfg.session_id})
                return
            except (OSError, InvalidHandshake, ConnectionClosed, TimeoutError) as exc:
                self.stats.connection_errors += 1
                if self.cfg.max_connect_attempts and attempts >= self.cfg.max_connect_attempts:
                    raise ConnectionError(f"could not connect to {self.cfg.url}") from exc
                delay = next(delays)
                log.warning("connect failed, retrying in %.2fs: %s", delay, exc)
                await asyncio.sleep(delay)

    async def _close(self) -> None:
        if self._reader is not None:
            self._reader.cancel()
            self._reader = None
        if self._conn is not None:
            with contextlib.suppress(ConnectionClosed, OSError):
                await self._conn.close()
            self._conn = None

    async def _send(self, message: str) -> bool:
        assert self._conn is not None
        try:
            await self._conn.send(message)
            return True
        except (ConnectionClosed, OSError):
            self.stats.connection_errors += 1
            await self._close()
            return False

    async def run(self) -> StreamStats:
        cfg, rec, stats = self.cfg, self.rec, self.stats
        loop = asyncio.get_running_loop()
        total = self._total_packets()
        stats.packets_total = total
        period = cfg.chunk_size / rec.sfreq / cfg.speed
        disconnect_every = (
            round(cfg.faults.disconnect_every_s * rec.sfreq / cfg.chunk_size)
            if cfg.faults.disconnect_every_s > 0
            else 0
        )
        # The clock starts once the first connection is up, so a slow initial handshake
        # doesn't count as an outage. After that, outages do cost packets (see module doc).
        await self._connect()
        t0, start_wall = loop.time(), time.time()
        held: str | None = None  # packet delayed by an injected reorder
        encoder = PacketEncoder(rec, cfg.session_id, cfg.chunk_size, cfg.send_truth)
        last_disconnect_seq = -1
        seq = 0
        while seq < total and not self._stop_requested:
            if self._conn is None:
                await self._connect(seq)
                due_now = int((loop.time() - t0) / period)
                if due_now > seq:  # packets that came due while we were offline are gone
                    stats.lost_while_disconnected += min(due_now, total) - seq
                    seq = due_now
                    held = None
                continue
            fate = self._injector.fate()
            delay = t0 + seq * period + fate.delay_s - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)

            if (
                disconnect_every
                and seq > 0
                and seq % disconnect_every == 0
                and seq != last_disconnect_seq
            ):
                last_disconnect_seq = seq
                stats.disconnects += 1
                await self._close()
                await asyncio.sleep(cfg.faults.reconnect_delay_s / cfg.speed)
                continue

            if fate.drop:
                stats.dropped += 1
                stats.dropped_after_last_sent += 1
            else:
                msg = encoder.encode(seq, start_wall)
                if fate.reorder and held is None:
                    held = msg
                    stats.reordered += 1
                else:
                    ok = await self._send(msg)
                    if ok:
                        stats.sent += 1
                        stats.dropped_after_last_sent = 0
                        if fate.duplicate and await self._send(msg):
                            stats.duplicated += 1
                        if held is not None and await self._send(held):
                            stats.sent += 1
                    held = None
            seq += 1

        if self._conn is not None:
            if held is not None and await self._send(held):
                stats.sent += 1
                stats.reordered_sent_last += 1
            if self._conn is not None:
                await self._send(json.dumps({"type": "end", "session_id": cfg.session_id}))
                await asyncio.sleep(0.05)  # let the end message flush before closing
            await self._close()
        log.info("session finished", extra={"session_id": cfg.session_id, **stats.__dict__})
        return stats
