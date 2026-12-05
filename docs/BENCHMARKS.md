# Benchmarks

Every number here comes from a result file in `benchmarks/results/` (JSON, one per run,
each with the machine it ran on and per-container CPU and memory). Scripts:
`scripts/measure_latency.py` (Phase 4), `scripts/load_test.py` (load sweep and 50-stream
A/B runs), `scripts/capacity_test.py` (backlog drain), `scripts/fault_test.py` (fault
scenarios). Nothing is typed in by hand.

**Machine for everything below:** Windows 11 laptop, Intel i7-1165G7 (**4 physical cores**,
8 logical), 16 GB RAM; Docker Desktop VM with 8 CPUs and 7.6 GB. The load generator runs on
the same machine as the system it measures. That is the most important caveat on this
page, and it is analysed in [Where the bottleneck is](#where-the-bottleneck-is).

## Summary

| Question | Answer (measured) |
|---|---|
| Latency target: p95 < 50 ms at 10 streams | **Met.** 34.2 / 35.8 ms (load sweep, 1 worker), 32.8 to 37.9 ms (Phase 4, real EEG) |
| Does one worker keep up with 50 real-time streams? | Yes in throughput (100 windows/s, none stale or lost), but p95 rises to 75 to 101 ms |
| Does adding workers help? | Backlog capacity 598 → 791 → 1,303 jobs/s with 1 → 2 → 4 workers; 50-stream p95 63 → 26 ms |
| Where is the bottleneck? | **The laptop's CPU, shared by the load generator and the system.** Load generator CPU predicts p95 with Spearman ρ = 0.94 over 20 runs |
| Fault tolerance | 5 end-to-end fault scenarios, 24 of 24 checks pass. No job is ever silently lost; every job is acked, skipped as stale, or counted lost |

## Phase 7: load sweep (1 / 10 / 25 / 50 streams)

**Setup.** Synthetic 64-channel, 160 Hz sessions (the compute cost does not depend on the
signal, and CI has no dataset), 16-sample packets, **real-time speed**, 60 s per run, one
worker. Each session produces 2 window jobs per second, so the offered load is 2 × streams
jobs/s. Every size was run twice: earlier runs showed identical runs can differ by several
times at the tail, so one run per size would not be a result.

```powershell
docker compose up -d --wait
python scripts/load_test.py --streams 10 --workers 1 --seconds 60 --tag sweep_r1
```

| Streams | Run | Offered /s | Throughput /s | Windows | Stale | Lost | p50 ms | p95 ms | p99 ms | max ms | Queue / worker p95 ms | Inference p95 ms | Max queue depth | Mean batch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 2 | 2.0 | 116 | 0 | 0 | 6.2 | 14.0 | 16.4 | 22.3 | 8.4 / 4.9 | 1.7 | 1 | 1.00 |
| 1 | 2 | 2 | 2.0 | 116 | 0 | 0 | 7.7 | 13.2 | 15.7 | 18.2 | 8.4 / 4.5 | 1.7 | 1 | 1.00 |
| 10 | 1 | 20 | 20.2 | 1,160 | 0 | 0 | 14.5 | **35.8** | 43.7 | 50.9 | 23.1 / 16.8 | 5.0 | 9 | 4.15 |
| 10 | 2 | 20 | 20.0 | 1,160 | 0 | 0 | 16.8 | **34.2** | 40.5 | 49.7 | 23.3 / 14.4 | 4.7 | 9 | 4.56 |
| 25 | 1 | 50 | 50.3 | 2,900 | 0 | 0 | 13.6 | 36.0 | 50.0 | 75.5 | 21.7 / 17.1 | 6.0 | 10 | 4.00 |
| 25 | 2 | 50 | 50.2 | 2,900 | 0 | 0 | 12.8 | 27.3 | 37.1 | 52.3 | 17.2 / 11.9 | 3.8 | 9 | 3.06 |
| 50 | 1 | 100 | 100.3 | 5,800 | 0 | 0 | 15.6 | 75.3 | 151.1 | 330.5 | 49.5 / 26.0 | 8.6 | 31 | 3.87 |
| 50 | 2 | 100 | 100.2 | 5,800 | 0 | 0 | 17.5 | 101.0 | 173.3 | 253.8 | 64.7 / 42.5 | 14.2 | 30 | 6.07 |

Throughput is predictions per second over the steady part of the run. In every run the job
books balance: `added = acked + stale + lost + dead-lettered + pending + lag`.

**Mean CPU per container, % of one logical CPU (peak in brackets):**

| Streams | Run | Load generator | Ingest | Worker | Redis | API | Total (all containers) |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 10 (108) | 6 (28) | 10 (49) | 6 (54) | 7 (41) | 46 |
| 1 | 2 | 8 (32) | 2 (3) | 11 (53) | 4 (41) | 9 (38) | 41 |
| 10 | 1 | 21 (116) | 19 (46) | 14 (50) | 8 (78) | 15 (50) | 83 |
| 10 | 2 | 20 (117) | 18 (45) | 15 (56) | 8 (82) | 15 (37) | 82 |
| 25 | 1 | 51 (144) | 32 (63) | 22 (71) | 16 (107) | 21 (50) | 151 |
| 25 | 2 | 58 (279) | 35 (69) | 24 (73) | 18 (103) | 28 (106) | 173 |
| 50 | 1 | 129 (550) | 67 (148) | 45 (128) | 30 (125) | 45 (174) | 330 |
| 50 | 2 | 114 (519) | 61 (115) | 40 (135) | 28 (124) | 30 (77) | 284 |

**Reading the sweep:**

1. **Up to 25 streams, latency barely grows.** p95 stays at 27 to 36 ms from 10 to 25
   streams. The median window still waits mostly in the queue behind the 0.5 s burst
   (every session's window completes at the same moment, the worst case; see Phase 4).
2. **At 50 streams one worker still keeps up, but the tail jumps.** Throughput is the full
   100 windows/s with nothing stale, but p95 is 75 to 101 ms and up to ~30 jobs queue.
3. **The model itself slows down under load, which it should not.** p95 inference time
   per call goes from 1.7 ms (1 stream) to 8.6 to 14.2 ms (50 streams) although a batch
   costs about the same. The same work taking 5 to 8 times longer means the worker is not
   getting the CPU. The next sections show why.

## Phase 7: worker scaling

![Worker-tier capacity and 50-stream latency with 1, 2 and 4 workers](images/scaling.png)

Left: **capacity**, measured by filling `ns:windows` with 10,000 jobs and timing how fast
the worker tier drains it (no streaming, so it isolates the workers). Right: 50 real-time
streams through the whole stack. Chart drawn from the result files by
`scripts/plot_scaling.py`.

| Workers | Backlog drain, jobs/s (rep 1 / rep 2) | 50 streams: throughput /s | Stale | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|---|---|
| 1 | 636 / 561 (mean 598) | 100.0 | 0 | 19.0 | 62.9 | 129.8 |
| 2 | 818 / 763 (mean 791) | 100.6 | 0 | 6.5 | 25.7 | 87.5 |
| 4 | 1,354 / 1,253 (mean 1,303) | 100.5 | 0 | 7.2 | 26.4 | 50.2 |

- **Capacity scales, but sub-linearly: 1.3x with 2 workers, 2.2x with 4.** With a full
  backlog every read gets a full batch of 32, so this is close to the ONNX + preprocessing
  ceiling per CPU. Four workers on four physical cores also share them with Redis and the
  OS, so linear scaling is not expected.
- **One worker has ~6x headroom over 50 real-time streams** (598 vs 100 jobs/s), so 50
  streams' tail latency is not about worker capacity. It comes from bursts and CPU stalls:
  a second worker cuts p95 by more than half by splitting each burst; going from 2 to 4
  workers does not improve p95 further (25.7 vs 26.4 ms), only p99.
- Method: all workers are started and warmed up first, then the whole backlog (21-channel
  jobs) appears at once (`RENAME` of a staging stream), and a Redis AOF rewrite is forced
  *before* timing because preloading 10,000 jobs triggers one. The first capacity runs were
  discarded because they had neither (workers started one after another, so the first one
  drained part of the backlog alone, and a rewrite landed mid-drain). The kept runs
  recorded 0 AOF rewrites during their drains.

## Phase 7: what fixed 50 streams

Before Phase 7, 50 real-time streams **did not work**: one worker fell behind, 637 windows
were skipped as stale and p95 was 2 s (the stale threshold). These are all 50-stream,
1-worker runs, in the order they were recorded; each row is one 60 s run.

| Change | Run | Throughput /s | Stale | p95 ms | Inference p95 ms | Load generator CPU % | Ingest CPU % | Redis CPU % | AOF rewrites |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | `before` | 86.2 | 637 | 2016.7 | 70.3 | 269 | 90 | 95 | 1 |
| Redis fixes | `redisfix` | 100.0 | 0 | 150.7 | 11.1 | 170 | 75 | 42 | 4 |
| + 21-channel jobs | `payload21` | 93.5 | 410 | 1591.7 | 54.0 | 271 | 96 | 46 | 2 |
| A/B, 64-channel jobs | `ab_all_1` | 89.3 | 442 | 1813.5 | 63.3 | 260 | 87 | 53 | 2 |
| A/B, 64-channel jobs | `ab_all_2` | 99.7 | 0 | 158.6 | 12.4 | 162 | 72 | 46 | 2 |
| A/B, 64-channel jobs | `ab_all_3` | 73.7 | 1146 | 2027.9 | 90.0 | 272 | 91 | 69 | 1 |
| A/B, 21-channel jobs | `ab_motor_1` | 99.6 | 0 | 678.4 | 33.2 | 231 | 83 | 41 | 1 |
| A/B, 21-channel jobs | `ab_motor_2` | 71.6 | 1477 | 1711.8 | 65.0 | 261 | 89 | 33 | 0 |
| A/B, 21-channel jobs | `ab_motor_3` | 89.5 | 542 | 1927.2 | 69.7 | 288 | 87 | 68 | 1 |
| Deflate **on**, 64 ch | `ab2_all_1` | 80.8 | 1115 | 2054.7 | 87.4 | 284 | 89 | 69 | 2 |
| Deflate **on**, 64 ch | `ab2_all_2` | 62.3 | 2027 | 1962.3 | 58.1 | 291 | 85 | 61 | 2 |
| Deflate **on**, 21 ch | `ab2_motor_1` | 104.8 | 77 | 1034.3 | 37.9 | 220 | 86 | 31 | 0 |
| Deflate **on**, 21 ch | `ab2_motor_2` | 85.8 | 658 | 1685.6 | 64.0 | 236 | 88 | 35 | 0 |
| Deflate **off**, 64 ch | `ab3_all_1` | 100.3 | 0 | 530.0 | 32.0 | 151 | 75 | 56 | 2 |
| Deflate **off**, 64 ch | `ab3_all_2` | 99.9 | 0 | 133.2 | 11.2 | 136 | 64 | 54 | 2 |
| Deflate **off**, 21 ch | `ab3_motor_1` | 99.8 | 0 | 52.5 | 4.9 | 113 | 60 | 29 | 0 |
| Deflate **off**, 21 ch | `ab3_motor_2` | 100.4 | 0 | 114.1 | 11.0 | 123 | 64 | 28 | 0 |
| (later) scaling run | `scale` | 100.0 | 0 | 62.9 | 7.5 | 104 | 57 | 30 | 1 |
| (later) sweep | `sweep_r1` | 100.3 | 0 | 75.3 | 8.6 | 129 | 67 | 30 | 2 |
| (later) sweep | `sweep_r2` | 100.2 | 0 | 101.0 | 14.2 | 114 | 61 | 28 | 1 |

What each change bought:

- **Redis fixes** (read streams in `MULTI/EXEC` instead of a Lua script, cap Redis memory,
  survive dead connections): Redis CPU fell from 95% to 42% and that run had no stale
  windows. Most later runs that still had compression on were back to stale windows, so
  one good run did not prove it was fixed.
- **21-channel window jobs** (the model only uses 21 of the 64 channels): in the `ab2`
  and `ab3` pairs, Redis CPU is about halved (28 to 35% vs 54 to 69%), as expected for 3x
  less data per job; in the noisier `ab` runs the difference is smaller. Its effect on
  latency is lost in run-to-run noise: identical 64-channel runs ranged from p95 159 to
  2,028 ms.
- **Encode each chunk once in the replayer** (80x cheaper per packet, measured when it was
  made): this lowered the load generator's own work, but its effect on these runs is not
  separable; it landed between the `ab` and `ab2` runs, which look alike.
- **Disable WebSocket per-message deflate** between device and ingest (compression plus
  decompression cost ~760 µs of CPU per packet): **the change that fixed it.** 8 of the
  10 A/B runs before it had stale windows; all four runs after it, and every 50-stream run
  since, had none. Load generator CPU fell from 220 to 291% to 113 to 151%, ingest from 85 to
  89% to 60 to 75%. EEG JSON compresses well, so this trades bandwidth for CPU, which is
  the right trade on a LAN; over a slow uplink it might not be.

## Where the bottleneck is

**The bottleneck on this machine is CPU, and the biggest consumer is the load generator,
which shares the laptop's 4 physical cores with the system under test.** It is not a
single service of the pipeline running out of capacity.

The evidence, from the 20 runs at 50 streams with 1 worker in the table above:

1. **Load generator CPU predicts tail latency.** Spearman rank correlation between the
   load generator's mean CPU and end-to-end p95: **ρ = 0.94** (p < 10⁻⁹). Total CPU of all
   containers: ρ = 0.95.
2. **The model's own compute slows down when the generator is busy.** Generator CPU vs.
   p95 inference time per call: **ρ = 0.88**. ONNX inference on a batch is a fixed
   amount of work; when it takes 30 to 90 ms instead of ~2 ms, the worker is waiting for a
   CPU, not doing more work. The same shows inside the sweep (1.7 ms at 1 stream, up to
   14 ms at 50).
3. **No pipeline stage is saturated on average.** At 50 streams the worker averages
   0.4 to 0.45 of a CPU, ingest 0.6 to 0.7, Redis 0.3, and one worker can drain 598
   jobs/s, 6x the offered load. The load generator averages 1.1 to 1.3 CPUs but **peaks at
   5.2 to 5.5 CPUs**: all 50 sessions send their packets in the same few milliseconds every
   100 ms, so for those moments the generator wants more cores than the laptop has, at
   exactly the moment every session's window completes and lands on the worker.
4. **Redis AOF rewrites are not the cause.** Redis rewrote its append-only file during
   most runs (0 to 4 times per run). Rewrites vs. p95: ρ = 0.08 (p = 0.75). Some of the
   best runs had 2 rewrites (`ab3_all_2`: 133 ms), and some of the worst had none
   (`ab_motor_2`: 1,712 ms).

**Caveat on cause and effect.** Across different code versions, the fixes lowered both
generator CPU and latency, which strengthens the correlation. But it holds within the same
code too: the three 64-channel `ab` runs on identical code had generator CPU of 162, 260
and 272%, and p95 of 159, 1,814 and 2,028 ms.

**What this means for the numbers on this page.** Latency at 50 streams is a property of
"system + generator on one 4-core laptop", not of the system alone; on separate machines
it would be lower. The definitive test, not run here, is to put the load generator on
a second machine (or measure on a Linux host without the Docker Desktop VM) and repeat
the sweep. For the 10-stream target the generator is small (0.2 of a CPU) and the result
is solid.

## Phase 4: end-to-end latency at 10 concurrent streams

**Target (spec):** p95 < 50 ms from the moment a window's last sample arrives at ingest to
the moment its prediction is published, at 10 concurrent streams.

**Result: met in all 6 runs.** p95 was 32.8 to 37.9 ms with one worker and 21.6 to 45.8 ms
with three. No window was lost in any run (1,160 windows each).

### Setup

- 10 sessions in parallel, one per held-out subject (fold-0 test subjects of the served
  model, none used in training), streamed at **real-time speed** for 60 s each by the
  replayer: packets of 16 samples (100 ms) at 160 Hz, 64 channels.
- Window jobs: 2 s window + 0.5 s pad, every 0.5 s per session, so 20 jobs/s in total.
- Served model `eegnet-motor-1.0.1`, one ONNX Runtime thread per worker.
- Everything runs in Docker Desktop on a Windows 11 laptop (Docker VM: 8 CPUs, 8 GB).
  All timestamps come from containers on the same VM clock (Linux, resolution well
  under 1 µs; a Windows host's `time.time()` in Python 3.11 ticks in ~1 to 16 ms steps, so
  latency is never measured there).
- Each configuration was run 3 times. One run is not enough here: identical runs differ
  by nearly 4x at p99 (28 vs. 108 ms with three workers, see below).

```powershell
docker compose up -d --wait
python scripts/measure_latency.py --sessions 10 --workers 1 --seconds 60
python scripts/measure_latency.py --sessions 10 --workers 3 --seconds 60
python scripts/measure_latency.py --summarize
```

### Results

| Workers | Run | Windows | Lost | Stale | Total p50 | p95 | p99 | max | Queue p50 / p95 | Worker p50 / p95 | Mean batch |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | run1 | 1160 | 0 | n/a | 18.9 ms | 37.9 ms | 43.1 ms | 55.3 ms | 11.0 / 26.1 ms | 6.7 / 14.5 ms | 4.21 |
| 1 | run2 | 1160 | 0 | n/a | 15.0 ms | 32.8 ms | 40.2 ms | 49.6 ms | 8.6 / 21.2 ms | 5.5 / 13.7 ms | 3.98 |
| 1 | run3 | 1160 | 0 | n/a | 14.2 ms | 36.4 ms | 47.7 ms | 77.9 ms | 7.9 / 21.6 ms | 5.4 / 15.8 ms | 3.89 |
| 3 | run1 | 1160 | 0 | n/a | 10.1 ms | 45.8 ms | 67.4 ms | 94.1 ms | 5.5 / 31.5 ms | 3.8 / 19.6 ms | 2.26 |
| 3 | run2 | 1160 | 0 | n/a | 8.8 ms | 21.6 ms | 28.4 ms | 41.8 ms | 4.9 / 13.2 ms | 3.6 / 8.8 ms | 2.24 |
| 3 | run3 | 1160 | 0 | n/a | 8.8 ms | 36.9 ms | 108.0 ms | 147.5 ms | 4.8 / 23.5 ms | 3.1 / 15.0 ms | 1.74 |

Stages (each prediction carries them, so they always add up):
**total = ingest** (window complete → job produced) **+ queue** (job produced → read by a
worker: ingest's write buffer, `XADD`, waiting in the stream) **+ worker** (read →
published: preprocessing the whole batch, one ONNX call, encoding). Ingest is under 1 ms at
p99 in every run, so it is left out of the table.

Live balanced accuracy over the 623 windows with a single known label was 48.2% in every
run (predictions are deterministic). It is a small sample of 10 people: the
cross-subject estimate of 45.7% in [`MODEL_RESULTS.md`](MODEL_RESULTS.md) is the reliable number.

### Analysis

1. **Queueing dominates, not compute.** With one worker, the median window spends 7.9 to 11
   ms in the queue and 5 to 7 ms in the worker; inference itself is 1.9 to 2.4 ms per batch
   (median).
   All 10 sessions started together, so their windows complete within the same few
   milliseconds every 0.5 s: a burst of 10 jobs. The worker takes what is there (mean
   batch about 4), and the rest of the burst waits for that batch. This is the worst case
   for a burst: real headsets would not be phase-aligned.
2. **Batching never waits, and it pays off under bursts.** A read takes whatever jobs are
   available and returns at once; there is no "wait until 32 jobs or 5 ms" timer. Batches
   form only when jobs are already waiting, which is exactly when a batch is cheaper than
   one ONNX call per window. Batch size is recorded on every prediction.
3. **Three workers halve the median but not the tail.** p50 drops from 14 to 19 ms to
   about 9 ms, because a burst is split three ways. p95 and p99 do not improve reliably:
   the slowest windows come in **time clusters** where all 10 sessions are slow together
   and *every* stage slows down at once (preprocessing that normally takes 1 ms took 17 ms).
   That is CPU being taken away from the containers (Docker Desktop VM / Windows host), not
   the pipeline; more workers compete for the same CPUs during such a stall. Measuring on
   Linux without the Docker Desktop VM would separate the two.
4. **Warm-up matters for a freshly started worker.** Before the model was warmed up at
   start, a new worker's first seconds had inference calls of 17 to 101 ms (normally ~2
   ms), which dominated the max latency of a scale-out run (144 ms). Workers now run the
   model on dummy batches of every size before joining the consumer group (0.65 s).


## Phase 7: fault tolerance, end to end

`scripts/fault_test.py` runs each scenario against the full Compose stack: 20 synthetic
sessions at real-time speed for 60 s, 2 workers, one fault injected 20 s in. It then lets
the system recover and drain, and checks what must hold. Every scenario also checks that
the job books balance for its time span:
`added = acked + stale + lost + dead-lettered + pending + lag`.

```powershell
python scripts/fault_test.py                     # all five, ~12 minutes
python scripts/fault_test.py --only worker_kill
```

**Result: 24 of 24 checks pass. In no scenario was a job silently lost:** every window job
was predicted, skipped as stale and counted, or (by design, under overload) counted as lost.

| Scenario | Fault | Jobs added | Predicted | Stale | Lost | What it shows |
|---|---|---|---|---|---|---|
| `packet_faults` | 2% dropped, 2% duplicated, 1% reordered packets, 20 ms jitter | 2,318 | 2,318 | 0 | 0 | Ingest's counters match what the replayer injected **exactly**: 227 duplicates detected of 227 sent, 113 late of 113 detectable reorders, 375 missing = 262 detectable drops + 113 late |
| `worker_kill` | A worker is killed **while holding unacknowledged jobs** | 2,320 | 2,320 | 0 | 0 | The survivor reclaimed the dead worker's job(s) (1 held, 1 reclaimed); every window of every session got a prediction, no gaps |
| `redis_restart` | `docker compose restart redis` (4.6 s down) | 2,320 | 2,158 | **162** | 0 | All workers and sessions recover; windows older than the stale threshold are skipped and counted |
| `ingest_restart` | `docker compose restart ingest` (2.4 s) | 2,028 | 2,028 | 0 | 0 | Every session reconnects and resumes, with exactly one gap each (recorded after the backoff fix below) |
| `postgres_outage` | Postgres stopped for 30 s | 2,320 | 2,320 | 0 | 0 | 1,220 predictions waited in Redis during the outage; afterwards all 2,320 were in Postgres, no gaps in any session |

Details worth knowing:

- **How `worker_kill` guarantees the worker holds jobs.** A batch takes ~2 ms, so a kill at
  a random moment almost always hits an idle worker and proves nothing about recovery
  (an earlier version of this test passed with `reclaimed = 0`). The test now freezes the
  worker (`docker pause`, the cgroup freezer, like `SIGSTOP`), asks Redis whether that
  consumer holds pending jobs, and if not lets it run a few ms and tries again. Once it
  holds jobs, it is killed while frozen: exactly a crash between reading a batch and
  acknowledging it. The test asserts the worker held jobs, `reclaimed > 0`, and reclaimed ≥
  held. In the recorded run it caught the worker holding 1 job on the 26th attempt (an
  earlier run on the previous build caught 4 on the 6th).
- **Redis restart: no data silently lost; windows older than the stale threshold are
  skipped and counted.** While Redis is down, ingest keeps receiving packets and buffers
  its writes; when Redis is back the queued window jobs are written, and workers skip the
  ones whose window completed more than `STALE_AFTER_S` (2 s) earlier, because a
  prediction that late is useless live. Each session lost 8 to 9 consecutive windows
  (about 4 to 4.5 s of predictions). The count depends on how long the restart takes:
  besides the recorded run (162 stale, 4.6 s restart), two earlier runs that are not kept
  as result files, because they predate the final code, gave 260 (7.1 s) and 64 (3.7 s).
  It is not "zero loss", and the system does not claim it is: the loss is bounded,
  visible on the dashboard, and accounted for. Redis runs with `appendonly yes`, so the
  streams themselves survive the restart.
- **Ingest restart, before and after a reconnect fix.** The first runs showed each session
  without predictions for ~9.7 s although `docker compose restart ingest` took 2.1 s. One
  cause was the replayer's reconnect backoff (0.1, 0.2, 0.4, 0.8, 1.6, then 2 s), whose
  retries often landed long after ingest was back. Phase 8 capped it at 0.5 s with jitter
  (waits from 0.05 s, each drawn from [b/2, b]). Same scenario, measured
  (`recovery` in the result files):

  | Run | Restart | Failed attempts per session | Offline per session | Prediction gap, median (max) |
  |---|---|---|---|---|
  | Before (2 s cap) | 2.1 s | 6.0 | 6.51 s | 9.70 s (9.70 s) |
  | After (0.5 s cap), run 1 | 2.4 s | 10.4 | 4.95 s | 7.95 s (8.90 s) |
  | After (0.5 s cap), run 2 | 2.4 s | 9.1 | 4.91 s | 8.00 s (8.20 s) |

  **The fix saves ~1.6 s of signal per session.** What remains, from ingest's logs of run
  2: ingest was unreachable for **4.2 s** (0.5 s graceful shutdown, 0.85 s for Docker to
  restart the container, and **2.9 s of Python start-up** before the server accepts
  connections); sessions reconnected on average ~0.7 s after it was ready (4.9 − 4.2 s;
  the same subtraction for the run before the fix gives ~2.3 s, assuming a similar
  4.2 s outage, which was not logged);
  and a restarted ingest has no state, so it needs a full 2 s window plus 1 s of filter
  padding of new data before its first window (3 s). Next lever: ingest's start-up time,
  or running two ingest replicas so a restart is not an outage. Only this scenario
  involves reconnecting, so the other four results were not rerun.
- **The fault test found a bug.** Ingest started each session's sequence tracking at
  whatever packet arrived first, so a lost **first** packet was never counted (and a first
  packet arriving after the second was called a duplicate instead of late). The device's
  hello message now carries an optional `next_seq`; ingest uses it only when it has no
  state for the session (a first connect, or after an ingest restart), so a reconnect to
  a running ingest still detects its gap, and older clients keep the old behaviour.

### Fault tolerance in the test suite (pytest, runs in CI)

- **Worker killed mid-stream** (`test_killing_a_worker_mid_stream_loses_no_windows`):
  two worker processes, one hard-killed (`TerminateProcess` / `SIGKILL`) while it held
  unacknowledged jobs. Every window ingest produced got a prediction; the dead worker's
  jobs were reclaimed by the survivor after 1 s of idleness. (The stale check is off in
  this test so that it can require a prediction for every window.)
- **Stale jobs** (`test_stale_jobs_are_skipped_and_counted_separately`): jobs whose window
  completed more than `STALE_AFTER_S` (default 2 s) before a worker reads them are
  acknowledged without a prediction and counted as `stale`, separately from `lost`.
- **Overload past the stream cap** (`test_overload_trimming_is_counted_as_lost`): three
  sessions at 40x real time into one deliberately slow worker with `ns:windows` capped at
  ~20 jobs. Most jobs are trimmed before any worker reads them. Every trimmed job is
  counted as lost, and the stream accounting balances exactly:
  `entries-added = acked + stale + lost_trimmed_undelivered + lost_trimmed_pending + dead_lettered + pending + lag`.

In the Phase 4 table, "Stale" is `n/a` for runs recorded before stale skipping existed.
Their worst latency was 148 ms, far below the 2 s threshold, so it could not have changed
them.

## What I would measure next

- **Load generator on a second machine** (or a Linux host without the Docker Desktop VM),
  then repeat the 50-stream sweep: the only way to separate the system's own tail latency
  from CPU contention with the generator.
- **Desynchronised sessions.** All sessions here start together, so every window completes
  in the same few milliseconds every 0.5 s, the worst case for bursts. Real headsets would
  not be phase-aligned.
- **Ingest beyond 50 streams.** At 50 streams ingest averages 0.6 to 0.7 of a CPU in one
  Python process. It is not the bottleneck yet, but it would be next; that is where the
  stretch goal (an ingest service in Go) would be measured.
