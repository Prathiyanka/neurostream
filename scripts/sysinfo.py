"""Machine description and per-container resource sampling, stored next to every benchmark.

Numbers without the machine they came from cannot be compared: a laptop running Docker
Desktop (a Linux VM on Windows) and a CI runner differ in CPU, memory and virtualization.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def host_info() -> dict[str, Any]:
    """CPU model, logical cores and RAM of the machine running Docker."""
    cpu, ram_gb = platform.processor(), None
    if platform.system() == "Windows":
        cpu = (
            _run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name",
                ]
            )
            or cpu
        )
        ram = _run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
            ]
        )
        ram_gb = round(int(ram) / 2**30, 1) if ram.isdigit() else None
    elif Path("/proc/cpuinfo").exists():
        m = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text())
        cpu = m.group(1).strip() if m else cpu
        m = re.search(r"MemTotal:\s*(\d+) kB", Path("/proc/meminfo").read_text())
        ram_gb = round(int(m.group(1)) / 2**20, 1) if m else None
    return {
        "os": platform.platform(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "ram_gb": ram_gb,
        "ci": bool(os.environ.get("CI")),
    }  # fmt: skip


def docker_info() -> dict[str, Any]:
    """What the containers actually get (Docker Desktop runs them in a VM with its own limits)."""
    raw = _run(["docker", "info", "--format", "{{json .}}"])
    if not raw:
        return {}
    d = json.loads(raw)
    return {
        "os": d.get("OperatingSystem"),
        "kernel": d.get("KernelVersion"),
        "server_version": d.get("ServerVersion"),
        "cpus": d.get("NCPU"),
        "memory_gb": round(d.get("MemTotal", 0) / 2**30, 1),
    }


def _service(name: str) -> str:
    """'neurostream-worker-2' -> 'worker'; one-off `compose run` containers (the load
    generators, 'neurostream-replayer-run-<id>') -> 'load-generator'."""
    if "-run-" in name:
        return "load-generator"
    m = re.match(r"^[^-]+-(.+?)(-\d+)?$", name)
    return m.group(1) if m else name


def _mib(text: str) -> float:
    m = re.match(r"([\d.]+)\s*([KMG]i?B|B)", text)
    if not m:
        return 0.0
    v, unit = float(m.group(1)), m.group(2)
    return v * {"B": 1 / 2**20, "KiB": 1 / 1024, "KB": 1 / 1024, "MiB": 1, "MB": 1,
                "GiB": 1024, "GB": 1024}[unit]  # fmt: skip


class ContainerSampler:
    """Samples `docker stats` in the background while a benchmark runs.

    CPU % is Docker's: 100% = one full core. Reported per service (workers summed)."""

    def __init__(self, interval_s: float = 2.0) -> None:
        self.interval_s = interval_s
        self.samples: list[dict[str, tuple[float, float]]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def __enter__(self) -> ContainerSampler:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(30)

    def _loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            out = _run(["docker", "stats", "--no-stream", "--format", "{{json .}}"])
            sample: dict[str, tuple[float, float]] = defaultdict(lambda: (0.0, 0.0))
            for line in out.splitlines():
                d = json.loads(line)
                if not d.get("Name", "").startswith("neurostream-"):
                    continue
                svc = _service(d["Name"])
                cpu = float(d["CPUPerc"].rstrip("%") or 0)
                mem = _mib(d["MemUsage"].split("/")[0].strip())
                c, m = sample[svc]
                sample[svc] = (c + cpu, m + mem)
            if sample:
                self.samples.append(dict(sample))
            self._stop.wait(max(0.0, self.interval_s - (time.monotonic() - t0)))

    def summary(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        services = sorted({s for sample in self.samples for s in sample})
        for svc in services:
            cpu = [sample[svc][0] for sample in self.samples if svc in sample]
            mem = [sample[svc][1] for sample in self.samples if svc in sample]
            out[svc] = {
                "cpu_pct_mean": round(sum(cpu) / len(cpu), 1),
                "cpu_pct_max": round(max(cpu), 1),
                "mem_mib_max": round(max(mem), 1),
            }
        return out
