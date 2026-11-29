"""Draw docs/images/scaling.svg from the benchmark result files (no typed-in numbers).

Two panels, one measure each (never two y-axes):
  left:  worker-tier capacity, jobs/s draining a backlog with 1, 2, 4 workers (mean of the
         repetitions as bars, each repetition as a dot), with the linear-scaling reference;
  right: 50 real-time streams, end-to-end p95 and p99 latency with 1, 2, 4 workers.

    python scripts/plot_scaling.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "benchmarks" / "results"
OUT = REPO / "docs" / "images" / "scaling.svg"

# Reference palette (validated: slots 1-2, light surface). Orange is < 3:1 on white, so
# every mark is also direct-labeled and BENCHMARKS.md carries the table.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
WORKERS = (1, 2, 4)


def load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def main() -> None:
    reps = sorted((RESULTS / "capacity").glob("rep*"))
    drains = {w: [load(r / f"drain_w{w}.json")["throughput_per_s"] for r in reps] for w in WORKERS}
    realtime = {w: load(RESULTS / "load" / f"s50_x1_w{w}_scale.json") for w in WORKERS}

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": TEXT,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": GRID,
            "svg.fonttype": "none",
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=100)
    for ax in (a, b):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)

    # ---- left: capacity
    x = range(len(WORKERS))
    means = [sum(drains[w]) / len(drains[w]) for w in WORKERS]
    a.bar(x, means, width=0.55, color=BLUE, edgecolor="white", linewidth=2, zorder=2)
    for i, w in enumerate(WORKERS):
        a.scatter([i] * len(drains[w]), drains[w], s=22, color=TEXT, zorder=3, linewidths=0)
        speedup = means[i] / means[0]
        a.annotate(
            f"{means[i]:,.0f}/s\n{speedup:.1f}x",
            (i, max(drains[w])),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            color=TEXT,
        )
    linear = [means[0] * w for w in WORKERS]
    for i, target in enumerate(linear):  # what perfectly linear scaling would give
        a.hlines(target, i - 0.32, i + 0.32, color=MUTED, linestyle=(0, (4, 3)), linewidth=1.5)
    a.annotate(
        "linear scaling", (2 + 0.32, linear[2]), xytext=(0, 5), textcoords="offset points",
        ha="right", va="bottom", fontsize=9, color=MUTED,
    )  # fmt: skip
    a.set_xticks(list(x), [f"{w} worker{'s' if w > 1 else ''}" for w in WORKERS])
    a.set_ylim(0, max(linear) * 1.12)
    a.set_ylabel("jobs per second")
    a.set_title(
        "Worker-tier capacity (draining a 10,000-job backlog)",
        loc="left", fontsize=11, color=TEXT, pad=12,
    )  # fmt: skip

    # ---- right: real-time latency
    p95 = [realtime[w]["latency"]["latency_ms"]["p95"] for w in WORKERS]
    p99 = [realtime[w]["latency"]["latency_ms"]["p99"] for w in WORKERS]
    b.plot(x, p95, color=BLUE, linewidth=2, marker="o", markersize=8, label="p95")
    b.plot(x, p99, color=ORANGE, linewidth=2, marker="s", markersize=8, linestyle=(0, (5, 2)),
           label="p99")  # fmt: skip
    for series, name in ((p95, "p95"), (p99, "p99")):
        for i, v in enumerate(series):
            b.annotate(
                f"{v:.0f} ms", (i, v), xytext=(0, 9), textcoords="offset points",
                ha="center", fontsize=9, color=TEXT,
            )  # fmt: skip
        b.annotate(name, (2, series[-1]), xytext=(12, 0), textcoords="offset points",
                   va="center", fontsize=9, color=TEXT)  # fmt: skip
    thr = [realtime[w]["throughput_per_s"] for w in WORKERS]
    b.set_xticks(list(x), [f"{w} worker{'s' if w > 1 else ''}" for w in WORKERS])
    b.set_xlim(-0.3, 2.45)
    b.set_ylim(0, max(p99) * 1.25)
    b.set_ylabel("end-to-end latency (ms)")
    b.legend(frameon=False, loc="upper right", fontsize=9)
    b.set_title(
        "50 real-time streams: latency\n"
        f"(throughput {min(thr):.0f}-{max(thr):.0f}/s at every size = the offered load)",
        loc="left", fontsize=11, color=TEXT, pad=12,
    )  # fmt: skip

    host = load(RESULTS / "load" / "s50_x1_w1_scale.json")["machine"]
    fig.text(
        0.01, 0.01,
        f"{host['host']['cpu']}, {host['docker']['cpus']} vCPUs (4 physical cores) via "
        f"{host['docker']['os']}; synthetic 64-ch EEG, 21-ch jobs. Dots: individual runs.",
        fontsize=8, color=MUTED,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    fig.savefig(OUT.with_suffix(".png"), facecolor="white", dpi=150)
    print(f"wrote {OUT.relative_to(REPO)} (+ .png)")


if __name__ == "__main__":
    main()
