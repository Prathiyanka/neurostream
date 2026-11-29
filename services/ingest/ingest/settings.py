from __future__ import annotations

import os
from dataclasses import dataclass

from neurostream_common.channels import MOTOR_CHANNELS


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    redis_url: str = "redis://localhost:6379/0"
    window_s: float = 2.0
    step_s: float = 0.5
    pad_s: float = 0.5  # filter settling pad; 0.5 s measured lossless (docs/MODEL_RESULTS.md)
    max_fill_s: float = 0.25  # gaps up to this long are filled; longer ones reset windowing
    queue_max_items: int = 512  # per-session write buffer (items = raw packets or windows)
    write_batch_max: int = 64  # max items per Redis pipeline round-trip
    # Raw packets kept per session, for live traces only: 30 s at 10 packets/s (the
    # dashboard shows 10 s). Was 1200 (2 min): ~5 MB per session for nothing.
    raw_maxlen: int = 300
    # Cap on the shared window-job stream. Jobs older than the workers' stale threshold
    # (2 s) are skipped anyway, so keeping more only costs memory and disk: 5000 jobs of
    # ~100 KB were 576 MB of Redis memory (measured). 1000 = 10 s of work at 50 streams.
    windows_maxlen: int = 1000
    # A session's raw stream is deleted this long after its device disconnects or ends
    # (cancelled if it reconnects). Without it every session ever run stayed in memory.
    raw_ttl_after_end_s: int = 600
    # Channels window jobs carry: "motor" (the 21 the served model uses; default), "all",
    # or a comma-separated list. Measured at 50 streams: 64-channel jobs (102 KB each) made
    # Redis the bottleneck; see docs/BENCHMARKS.md. A model can only be served if its
    # channels are a subset of these (the API refuses the hot-swap otherwise).
    payload_channels: str = "motor"

    def payload(self) -> tuple[str, ...] | None:
        """The payload channel names, or None for "all channels of each session"."""
        if self.payload_channels == "all":
            return None
        if self.payload_channels == "motor":
            return MOTOR_CHANNELS
        return tuple(c.strip() for c in self.payload_channels.split(",") if c.strip())

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            redis_url=_env("REDIS_URL", cls.redis_url),
            window_s=float(_env("WINDOW_S", str(cls.window_s))),
            step_s=float(_env("STEP_S", str(cls.step_s))),
            pad_s=float(_env("PAD_S", str(cls.pad_s))),
            max_fill_s=float(_env("MAX_FILL_S", str(cls.max_fill_s))),
            queue_max_items=int(_env("INGEST_QUEUE_MAX_ITEMS", str(cls.queue_max_items))),
            write_batch_max=int(_env("INGEST_WRITE_BATCH_MAX", str(cls.write_batch_max))),
            raw_maxlen=int(_env("RAW_STREAM_MAXLEN", str(cls.raw_maxlen))),
            windows_maxlen=int(_env("WINDOWS_STREAM_MAXLEN", str(cls.windows_maxlen))),
            raw_ttl_after_end_s=int(_env("RAW_TTL_AFTER_END_S", str(cls.raw_ttl_after_end_s))),
            payload_channels=_env("PAYLOAD_CHANNELS", cls.payload_channels),
        )
