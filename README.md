# NeuroStream

> Real-time EEG streaming and motor-imagery classification platform.
> **Research / portfolio project — not a medical device.**

NeuroStream streams brain (EEG) signals in real time, runs them through a low-latency,
fault-tolerant pipeline, classifies motor imagery (rest / imagined left fist / imagined
right fist) with a model I trained and evaluated on people it never saw, and shows it all
on a live dashboard. A replayer service plays recorded EEG from the PhysioNet EEGMMIDB
dataset as if it came from a headset, so the rest of the system works the same with real
hardware.

![Demo: a live session on the dashboard; one of two workers is killed while holding a job, is marked lost, and the other worker reclaims its job while predictions continue](docs/images/demo.gif)

*Real time, 42 s, recorded headlessly with Playwright
([`dashboard/scripts/record-demo.mjs`](dashboard/scripts/record-demo.mjs)). Held-out subject
1 (never trained on) at real-time speed, plus 9 synthetic background sessions, two workers.
From about 6 s, one worker is repeatedly frozen until it holds an unacknowledged job; at
about 19 s it is killed. It turns **Lost** after 5 s without heartbeats, the other worker
reclaims its job (**Reclaimed 1**), and predictions continue with nothing stale or lost.*
***The accuracy shown is one subject over about a minute** (it climbs from 44% to 65% in this
clip). **The cross-subject estimate on people the model never saw is 45.7%** (95% CI 43.7% to
47.7%, chance 33.3%; see [`docs/MODEL_RESULTS.md`](docs/MODEL_RESULTS.md)).*

## Results at a glance

Every number below comes from a result file in the repo (`benchmarks/results/`,
`ml/results/`), produced by a script you can rerun. Machine: a 4-core Windows laptop
running everything in Docker Desktop.

| What | Result |
|---|---|
| End-to-end latency, 10 real-time streams (target p95 < 50 ms) | **p95 34 to 36 ms** (load sweep), 33 to 38 ms (Phase 4, real EEG) |
| 50 real-time streams | Full throughput (100 windows/s), 0 stale or lost; **p95 26 ms with 2 workers** |
| Worker-tier capacity (draining a backlog) | 598 / 791 / 1,303 jobs/s with 1 / 2 / 4 workers |
| Fault tolerance | 5 end-to-end fault scenarios, **24 of 24 checks pass**; no job is ever silently lost |
| Model (3 classes, unseen people) | **45.7% balanced accuracy** (chance 33.3%), EEGNet; CSP+LDA baseline 43.3% |
| Tests | 158 pytest (unit + integration against real Redis and Postgres), 34 Vitest, Playwright e2e; all in CI |

## Architecture

![Architecture: the replayer streams over WebSocket to ingest, which writes self-contained window jobs to a Redis stream; inference workers in a consumer group publish predictions to another stream, which the API persists to Postgres and pushes to the dashboard. Green notes mark the guarantee each part provides.](docs/images/architecture.svg)

The key design choice: **ingest builds self-contained window jobs** (2 s of signal plus 0.5
s of history for the filter), so **workers are stateless**. Any worker can process any job,
scaling out is "start more workers", and a crashed worker's jobs are simply reclaimed by
another (see [Design decisions](#design-decisions-and-trade-offs)).

Open **http://localhost:8080** for the dashboard. The API is the only thing a client talks
to (the dashboard reaches it through nginx on the same origin): it starts replays through
the replayer service, stores every prediction in Postgres exactly once, hot-swaps the
served model, and streams live predictions, metrics and EEG traces over a WebSocket.

**No authentication.** This is a local research/portfolio system: every endpoint is open
to whoever can reach the port. Before exposing it beyond localhost it would need auth
(and TLS), which is out of scope here.

## Quickstart

Requirements: Python 3.11+, Docker Desktop (Windows, macOS or Linux), Node 22 for the
dashboard tooling.

```powershell
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
copy .env.example .env            # macOS/Linux: cp .env.example .env

python scripts/download_data.py --subjects 1-5   # or omit --subjects for all 109 (~1 GB)
docker compose up -d --build --wait              # everything; --build so code changes are picked up
docker compose up -d --wait --scale worker=3     # more workers: same consumer group
curl http://localhost:8000/health
# Dashboard: http://localhost:8080   API docs: http://localhost:8000/docs

pytest                            # unit + integration tests (integration needs the stack up)
pytest -m "not integration"       # unit tests only, no Docker needed

cd dashboard
npm ci
npm run dev                       # http://localhost:5173, proxies /api and /ws to :8000
npm test                          # Vitest: components and client logic
npx playwright install chromium   # once
npm run e2e                       # browser smoke test against the running stack (:8080)
```

Stream EEG into the pipeline, measure it, break it:

```powershell
# Two real subjects at 10x speed with 2% dropped and 2% duplicated packets
docker compose run --rm replayer --url ws://ingest:8001/ws/device --data-dir /data `
    --subjects 1 2 --speed 10 --max-seconds 30 --drop-prob 0.02 --duplicate-prob 0.02 --seed 1

# Or from the host, without the dataset (synthetic signal)
python -m replayer --synthetic 3 --speed 5 --max-seconds 20

# Watch predictions
docker compose exec redis redis-cli XREVRANGE ns:predictions + - COUNT 1

# Measure and break (results land in benchmarks/results/)
python scripts/measure_latency.py --sessions 10 --workers 1 --seconds 60
python scripts/load_test.py --streams 50 --workers 2 --seconds 60
python scripts/capacity_test.py --workers 1 2 4 --jobs 10000
python scripts/fault_test.py      # five fault scenarios against the running stack, ~12 min
```

Example (real output from the replayer run above): the replayer reports what it injected,
and ingest's counters in Redis (`ns:metrics:ingest:<session>`) match it exactly:

| session | sent | dropped | duplicated | ingest accepted | ingest duplicates | ingest gaps | windows |
|---|---|---|---|---|---|---|---|
| sub001 | 294 | 6 | 5 | 294 | 5 | 6 | 56 |
| sub002 | 291 | 9 | 4 | 291 | 4 | 9 | 56 |

Replayer flags: `--speed`, `--loop`, `--max-seconds`, `--chunk-size`, and fault injection
with `--drop-prob`, `--duplicate-prob`, `--reorder-prob`, `--jitter-ms`,
`--disconnect-every-s`, `--reconnect-delay-s` and `--seed`.

## Results

### Model

Three classes (rest / imagined left fist / imagined right fist), evaluated on **people the
model never saw** (5-fold cross-subject over 106 subjects). Full write-up, including what
did not work: [`docs/MODEL_RESULTS.md`](docs/MODEL_RESULTS.md).

| Model | Balanced accuracy (chance 33.3%) | 95% CI over subjects |
|---|---|---|
| CSP+LDA, 21 motor channels (baseline) | 43.3% | 41.4% to 45.1% |
| **EEGNet, 21 motor channels (served)** | **45.7%** | 43.7% to 47.7% |
| EEGNet, all 64 channels | 46.7% | 44.8% to 48.7% |

EEGNet beats the baseline by +2.4 pt (paired over subjects, CI +1.1 to +3.8). All 64
channels add +1.1 pt, which is not distinguishable from zero (CI −0.2 to +2.4), at 3x the
data per window and twice the latency, so the 21-channel model is the one served. Filter +
ONNX inference takes 0.90 ms per window (p50, one CPU thread, offline benchmark).
Cross-subject EEG decoding is hard; these numbers are honest, not inflated.

### Latency (10 concurrent real-time streams)

10 held-out subjects streamed concurrently at real-time speed through the whole stack
(replayer → ingest → Redis → worker → published prediction), 3 runs per configuration.
Full method and analysis: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

| Workers | Latency p50 | p95 (target < 50 ms) | p99 | Windows lost |
|---|---|---|---|---|
| 1 | 14.2 to 18.9 ms | **32.8 to 37.9 ms** | 40.2 to 47.7 ms | 0 of 3,480 |
| 3 | 8.8 to 10.1 ms | **21.6 to 45.8 ms** | 28.4 to 108.0 ms | 0 of 3,480 |

Ranges are over the 3 runs. Most of the time is queueing behind a burst (all 10 sessions'
windows complete together every 0.5 s), not compute: inference is about 2 ms per batch.

### Load (1 to 50 streams) and where the bottleneck is

Load sweep, synthetic 64-channel sessions at real-time speed, one worker, two runs per size
(full tables, CPU per container and analysis in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)):

| Streams | Throughput (windows/s) | Stale or lost | Latency p50 | p95 | p99 |
|---|---|---|---|---|---|
| 1 | 2.0 | 0 | 6.2 / 7.7 ms | 14.0 / 13.2 ms | 16.4 / 15.7 ms |
| 10 | 20.2 / 20.0 | 0 | 14.5 / 16.8 ms | **35.8 / 34.2 ms** | 43.7 / 40.5 ms |
| 25 | 50.3 / 50.2 | 0 | 13.6 / 12.8 ms | 36.0 / 27.3 ms | 50.0 / 37.1 ms |
| 50 | 100.3 / 100.2 | 0 | 15.6 / 17.5 ms | 75.3 / 101.0 ms | 151.1 / 173.3 ms |

![Worker-tier capacity and 50-stream latency with 1, 2 and 4 workers](docs/images/scaling.png)

- **Scaling the worker tier:** draining a 10,000-job backlog, 1 / 2 / 4 workers handle
  598 / 791 / 1,303 jobs/s; at 50 streams p95 drops from 63 ms (1 worker) to 26 ms (2 or 4).
- **Bottleneck: this laptop's 4-core CPU, shared by the load generator and the system.**
  Over 20 runs at 50 streams, the load generator's CPU use predicts p95 latency (Spearman
  ρ = 0.94), and even the model's fixed-size inference calls slow down 5 to 8x when the
  generator is busy. No pipeline stage is saturated. Redis log rewrites were ruled out
  (ρ = 0.08).
- **What fixed 50 streams:** before hardening, 50 real-time streams did not keep up at all
  (637 windows skipped, p95 2 s). Disabling WebSocket per-message compression (~760 µs of
  CPU per packet) was the change after which no run had stale windows.

### Fault tolerance (end to end)

`scripts/fault_test.py` streams 20 real-time sessions through the full stack, injects one
fault, lets it recover and checks that the job books balance:
`added = acked + stale + lost + dead-lettered + pending + lag`. **24 of 24 checks pass.**

| Fault | Outcome |
|---|---|
| 2% dropped, 2% duplicated, 1% reordered packets, jitter | Ingest's counters match exactly what was injected; every window predicted |
| Worker killed **while holding unacknowledged jobs** | The survivor reclaims them; every window predicted, no gaps |
| Redis restarted (4.6 s) | **No data silently lost; windows older than the stale threshold are skipped and counted** (162 windows, about 4 s per session) |
| Ingest restarted | Every session reconnects and resumes; nothing lost; ~8 s gap per session (4.2 s of it is ingest's own restart) |
| Postgres down 30 s | 1,220 predictions wait in Redis; afterwards all 2,320 are stored, no gaps |

The fault tests found two real problems, both fixed: a lost *first* packet of a session
went uncounted, and the replayer's reconnect backoff (up to 2 s) overshot an ingest
restart, costing each session ~1.6 s more signal than needed.

## Dashboard

![NeuroStream dashboard: live EEG, prediction, accuracy and latency charts with a hot-swap marker, and a killed worker shown as lost](docs/images/dashboard.png)

A real session (held-out subject 1, real time, two workers). About a minute in, the model
was hot-swapped from `motor 1.0.1` to `motor 1.0.0` (dashed markers on both charts; the
prediction panel shows which model made each prediction), then one worker container was
killed with `docker kill`. It stays in the worker panel as **lost**, with how long ago its
last heartbeat was, while the other worker carries the session.

- **Live EEG** for any of the 21 motor channels (C3 / Cz / C4 by default), drawn on a
  canvas every frame; gaps from lost packets show as breaks, not interpolated lines.
- **Prediction** with probability bars, the true label beside it, latency, batch size and
  the worker and model that made it.
- **Rolling balanced accuracy** (with the 33% chance line) and **latency p50 / p95** (with
  the 50 ms target), each with a marker where the model changed.
- **System tiles**: workers, queue depth, dropped and duplicate packets, and job outcomes
  (stale, lost, dead-lettered, reclaimed). **Worker panel**: heartbeat age, model, status
  (healthy / loading model / heartbeat late / model error / lost).
- **Controls**: start a replay (recorded subject or synthetic, speed, duration, fault
  injection), stop it, switch the session being watched, hot-swap the model.
- **Connection badge**: Live / Connecting / "Reconnecting in N s", with automatic
  reconnect (jittered exponential backoff, a 5 s connect timeout, and a watchdog that
  drops a connection that goes silent).

## API

Interactive docs at http://localhost:8000/docs once the stack is up.

| Endpoint | What it does |
|---|---|
| `POST /sessions` | Start a replay: `{"subject": 7, "speed": 1, "max_seconds": 60, "faults": {"drop_prob": 0.02}}` (or `"synthetic": true`). Sent to the replayer service. |
| `GET /sessions`, `GET /sessions/{id}` | Sessions from Postgres; one session's summary: predictions stored, balanced accuracy, latency p50/p95/p99, models used, ingest counters. |
| `DELETE /sessions/{id}` | Stop a replay the API started (it still ends cleanly at ingest). |
| `GET /sessions/{id}/predictions` | Stored predictions, in window order. |
| `GET /models`, `PUT /models/active` | Available models, the active one and what each worker serves; hot-swap with `{"model": "eegnet-motor-1.0.0"}`. |
| `GET /metrics`, `GET /metrics/history` | Workers, queue, job outcomes (acked / stale / lost / dead-lettered), ingest totals; history from 5 s snapshots in Postgres. |
| `WS /ws/live?session=<id>&channels=C3,Cz,C4` | Live predictions, metrics every second, and EEG traces at 40 Hz. |

Example (real run, `subject 1` at 5x speed, model hot-swapped from `eegnet-motor-1.0.1` to
`1.0.0` three seconds in): 76 of 76 windows stored, switch at window 3519 with no gap in
the window sequence, session latency p50 5.6 ms / p99 14.2 ms.

## Design decisions and trade-offs

### Streaming pipeline

- **Stateless workers via self-contained window jobs.** The spec had workers read raw packets
  through a consumer group. But a consumer group hands each message to *any* worker, while
  causal filtering and sliding windows need the session's recent history. So ingest builds
  the windows instead. Each job carries the 2 s window plus 0.5 s of earlier samples (the
  pad), so the filter has settled before it reaches the part that gets classified. The pad
  was 1 s until the ML work measured the filter's settling time; 0.5 s costs no accuracy.
  Any worker can then process any job: scaling is just "start more workers", and a crashed
  worker's pending jobs can be reclaimed by another with nothing to rebuild.
  - *Cost:* data amplification. A window job carries 5x the raw signal (span / step =
    400 / 80 samples). Load tests then justified cutting it 3x: jobs carry only the
    model's 21 channels, which about halved Redis CPU at 50 streams (float16 was not
    needed).
  - *Alternative rejected:* sticky session-to-worker assignment (leases). It's less data,
    but rebalancing and crash recovery are harder (the new owner must rebuild filter
    state), and that's exactly the part the project needs to show is correct.
  - Windows have a deterministic id `session:end_sample`, so a window reprocessed after
    a crash can be de-duplicated downstream.
- **Sequence policy: detect, don't reorder.** Packet seq ahead of expected = gap (packets
  presumed lost); behind = *late* if it was marked missing, otherwise *duplicate*. There is
  no reorder buffer, because it would add latency to every packet to fix a rare event.
  The device's hello says which seq it starts at (`next_seq`), so even a lost *first*
  packet is counted; the fault test found that it was not before.
  Short gaps (<= 0.25 s) are filled by holding the last value. Those samples are labeled
  unknown and counted per window. Longer gaps restart the window grid instead of
  inventing signal.
- **Backpressure: bounded per-session buffers, drop oldest.** The WebSocket reader never
  waits on Redis. If Redis stalls, a session's buffer fills and its oldest items are dropped
  and counted. For real-time data, fresh beats stale, and one session can't starve another.
  Writes are batched into one Redis pipeline round trip per batch.
- **Workers: take what is available, publish, then acknowledge.** A worker reads up to 32
  jobs but never waits for a batch to fill: if one job is there, it processes one. Batches
  form on their own under bursts, which is exactly when one ONNX call for many windows
  pays off. Predictions are published (durable stream + live pub/sub) *before* the job is
  acknowledged, so a crash can produce a duplicate prediction but never lose one
  (at-least-once; the deterministic window id lets the API de-duplicate).
- **Wire formats:** JSON over WebSocket from the device (easy to debug, and Pydantic
  validates it). Raw little-endian float32 bytes inside Redis (compact, and decoding is a
  zero-copy view). Load tests showed JSON parsing is not the bottleneck at 50 streams
  (ingest averages 0.6 to 0.7 of a CPU), but WebSocket per-message compression was: about
  760 µs of CPU per packet. It is now off between device and ingest, trading bandwidth
  (which a LAN has) for CPU (which this laptop does not).
- **Replayer timing uses an absolute schedule** (packet k due at `t0 + k * period`), so
  late wake-ups (Windows timers have ~15 ms granularity) never accumulate into drift. Like
  a real headset, it doesn't buffer while disconnected: packets due during an outage are
  lost, and ingest sees the gap. That is also why its reconnect backoff is capped low
  (0.5 s, jittered): every second spent waiting after the server is back is lost signal.
- **The replayer is its own service, commanded over HTTP.** The API never simulates the
  device in its own process, so heavy replays (load tests) cannot slow the API. HTTP, not
  a Redis command channel, because a start command needs an immediate answer (the
  session id, or "subject 88 is excluded"), which HTTP gives as a status code. Commands
  should also fail fast when the replayer is down instead of being queued and replayed
  later. Load tests run the replayer's command-line mode in their own containers.
- **Ground truth travels beside the signal, never inside it.** `truth.labels` is a
  separate field of each packet and of each window job. The model only ever gets `data`.

### Reliability and accounting

- **Crash recovery: reclaim, then dead-letter.** Every 0.5 s, each worker takes over jobs
  another worker has held unacknowledged for 1 s (`XAUTOCLAIM`). 1 s is ~100x a normal
  batch, so live workers keep their jobs, and short enough that recovered jobs are still
  fresh enough to be worth predicting. A job that can never work
  (wrong sampling rate, unknown session) is set aside in `ns:windows:dead` at once; one
  delivered more than 3 times is too, so a poison message cannot crash workers forever.
- **Stale jobs are skipped, not processed late.** Under overload, a prediction for a
  window that completed seconds ago is useless live and delays fresher ones. A worker
  acknowledges such jobs without running the model and counts them as `stale` (threshold
  `STALE_AFTER_S`, default 2 s; 0 disables). Stale is counted separately from lost: the
  data arrived, the system chose to drop it.
- **Lost jobs are counted, exactly.** `ns:windows` is capped (`MAXLEN ~ 5000`) so an
  overload cannot exhaust Redis memory, but trimming deletes jobs whether or not anyone
  acknowledged them. Redis 7 keeps a consumer group's `entries-read` as a position in
  everything ever added, so a read that jumps over trimmed jobs reveals how many it
  skipped. Workers read the position, the jobs and the position again in one `MULTI/EXEC`
  transaction, which keeps the count exact with many workers reading. (The first version
  used a Lua script; measured, moving ~100 KB jobs through Lua cost ~350 µs each and
  blocked Redis's single thread, so it was replaced.) Trimmed jobs that were pending show
  up when they are reclaimed. Tests check that the books balance:
  `entries-added = acked + stale + lost + dead-lettered + pending + lag`.
- **Persistence: own consumer group, unique window id, ack after commit.** The API reads
  `ns:predictions` with consumer group `api` and stores batches with
  `INSERT ... ON CONFLICT (window_id) DO NOTHING`, acknowledging only after the commit.
  Delivery is at-least-once (a worker crash can duplicate a prediction; so can an API
  restart between commit and ack); the unique key makes the table exactly-once. Tested
  with a duplicated prediction, with a persister "crashing" between read and store, and
  with Postgres down for 30 s.
  - *Trade-off:* the persister runs inside the API process. It is simple and fast enough
    here; if it ever falls behind, it moves to its own service unchanged, because it
    already has its own consumer group and its own metrics (`ns:metrics:persister`).
- **Fault tests prove crash recovery, not just survival.** Killing a worker at a random
  moment almost always hits an idle one (a batch takes ~2 ms), so a "kill a worker" test
  usually proves nothing. The test freezes the worker (`docker pause`) until Redis shows
  it holds unacknowledged jobs, then kills it, and asserts the jobs were reclaimed.
- **Sessions cannot stay "running" forever.** If the replayer restarts it loses its
  in-memory replays; ingest sees those devices disconnect and never return. After 30 s
  the API marks such sessions *interrupted*, and stopping one the replayer no longer knows
  succeeds instead of failing.

### ML and serving

- **Data subjects are verified, not assumed.** `download_data.py` checks every recording
  (sampling rate, channel count, duration, annotation labels, trial count) and writes
  `data/subject_report.json`. Training and replay read that report instead of a
  hard-coded exclusion list, and the report shows where it agrees or disagrees with the
  commonly cited exclusions (88, 92, 100, 104). **Result on runs 4/8/12:** 106 of 109
  subjects pass. Subjects 88, 92 and 100 are excluded: they were recorded at 128 Hz, not 160 Hz.
  Subject 104 passes every check. Its run 8 is shorter (106 s, 13 trials, vs. 125 s and 15
  trials for most subjects), but the data is valid, so it is kept.
- **Evaluate on unseen people, report balanced accuracy, bootstrap over subjects.** Half
  the windows are `rest`, so plain accuracy rewards "always rest" with 49.5%. Windows from
  one person are correlated, so CIs resample subjects, not windows, and model comparisons
  are paired per subject. See [`docs/MODEL_RESULTS.md`](docs/MODEL_RESULTS.md).
- **Training and serving share one windowing implementation.** `neurostream_common.windowing`
  has an offline `extract_windows` (training) and a `StreamingWindower` (ingest). A test feeds
  the same signal through both in chunk sizes from 1 to 500 and requires byte-identical
  windows. End-to-end tests check that what lands in Redis equals the offline windows, and
  that the predictions the running system publishes for a held-out subject equal the
  offline pipeline's to 2e-6. This prevents train/serve skew, a classic silent accuracy
  killer.
- **The model card is the train/serve contract.** Each exported model ships with the
  channels, filter, pad and normalization it was trained with, plus a SHA-256 of the ONNX
  file (weights embedded, so the hash covers them). Workers rebuild their input from the
  card, and the exported model is re-scored through the exact float32 serving path.
- **Workers refuse a model whose hash does not match its card**, and warm the model up
  (dummy batches of every size) before taking traffic: measured, a cold worker's first
  inference calls took up to 101 ms instead of ~2 ms.
- **Model hot-swap without restarts.** `PUT /models/active` verifies the model's hash and
  sets `ns:model:active`. Each worker checks it about once a second, loads and warms up
  the new model on a background thread while serving with the old one, and swaps between
  two batches. A model that fails to load is reported in the worker's heartbeat and the
  old one keeps serving. New workers start on the active model.
- **Long training runs are resumable and deterministic.** Results are saved after every
  fold and the full training state (model, optimizer, both RNGs) after every epoch. A
  resumed run is bit-identical to an uninterrupted one (tested). Indexing one memory-mapped
  window array instead of copying splits keeps the 64-channel set (1.7 GB) from being
  duplicated in RAM.

### API, dashboard and tooling

- **Latency is measured on every prediction, by stage.** Each prediction carries ingest,
  queue and worker times that add up to the total, plus its batch size. That is what
  showed queueing, not compute, dominates (see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)).
- **Live traces are display-only.** `/ws/live` reads the raw packets ingest stores in
  `ns:raw:{session}` (validated, de-duplicated, unfiltered), keeps the channels a client
  asked for and averages blocks of 4 samples (160 to 40 Hz). The model never sees this
  path. Each client has a bounded drop-oldest queue, so a slow browser cannot slow
  anything else.
- **asyncpg for the API, psycopg for migrations.** psycopg's async mode needs a selector
  event loop, which Windows does not use by default; asyncpg works everywhere. Alembic
  runs synchronously, where psycopg is fine. A test checks that the migration and the
  schema in code never drift apart.
- **Dashboard: canvas, no chart library, same origin.** The EEG traces must be canvas
  (40 Hz x several channels would be thousands of DOM nodes), so the small line charts use
  the same approach: one rendering model, a 78 KB gzipped bundle (mostly React), and
  hot-swap markers are a few lines. Trace samples live in ring buffers outside React state,
  read by `requestAnimationFrame`, so React does not re-render 40 times a second. The
  browser only talks to its own origin (`/api`, `/ws`), proxied by Vite in development and
  nginx in the container: no CORS, identical URLs everywhere.
- **Reconnect, tested against a real outage.** Restarting the API with the dashboard open
  first showed one attempt hanging for 19 s (nginx waited on the stopped container with
  its 60 s default, and the client had no connect timeout). Fixes: a 5 s connect timeout
  in the client, a 3 s upstream connect timeout in nginx, and nginx re-resolving the API
  through Docker's DNS, because a literal host in `proxy_pass` is resolved once and kept,
  so a recreated API container at a new IP (verified: .8 to .9) would never be reached.
  Recovery after the restart went from 37 s to 13 s, most of it the API starting up.
- **Workers that vanish stay visible.** The API lists only workers with a live heartbeat
  key, so the dashboard remembers the workers it has seen and shows a missing one as
  *lost* for a minute. Heartbeat age is computed against the server's timestamp, not the
  browser's clock, so a skewed laptop clock cannot make healthy workers look late.
- **Every benchmark result records its machine.** Each result file carries the host and
  Docker VM it ran on, plus each container's CPU and memory, which is what made the CPU
  bottleneck visible. The demo GIF is scripted too (Playwright plus Chromium's screencast,
  resampled by paint timestamp so it plays in real time).
- **Python helper scripts instead of a Makefile** so everything runs on Windows.
- **Integration tests are marked** (`-m integration`) so unit tests run without Docker;
  CI runs both, with Redis and Postgres as service containers, plus the dashboard build,
  Vitest and a Playwright smoke test against the full Compose stack.

## What I'd do next

- **Separate the load generator from the system under test.** On one 4-core laptop the
  generator's CPU use explains the 50-stream tail latency (ρ = 0.94). Running it on a second
  machine, or on Linux without the Docker Desktop VM, would measure the system alone.
- **Make an ingest restart cheaper.** After the backoff fix, most of the ~8 s gap per
  session is ingest's own restart (2.9 s of Python start-up) and the 3 s of data a fresh
  ingest needs before its first window. Two ingest replicas behind a load balancer would
  turn a restart into a reconnect.
- **Improve the model, one measured change at a time** (Phase 9 of the
  [spec](PROJECT_SPEC.md)): early-stopping patience, Euclidean alignment across subjects,
  temporal smoothing of predictions, and per-user fine-tuning with a few minutes of
  calibration data.
- **Ingest in Go** for higher throughput, benchmarked against the Python version with the
  same load tests.
- **Authentication and TLS** before running it anywhere but localhost.

## Tech used

Python 3.11, asyncio, FastAPI, WebSockets, Pydantic v2, NumPy, MNE-Python, Redis Streams
(consumer groups, `MULTI/EXEC`), PostgreSQL, SQLAlchemy 2 (Core, asyncpg) + Alembic, httpx,
PyTorch, ONNX / ONNX Runtime, scikit-learn, Docker Compose, pytest (+ pytest-asyncio), ruff,
mypy (strict), GitHub Actions, React 19, TypeScript, Vite, Canvas 2D, Vitest + Testing
Library, Playwright, nginx.

## What I learned

- **Consumer groups and stateful stream processing don't mix without extra design work.**
  That one realization drove the whole window-job architecture.
- **A fault test is only as good as its fault.** The first worker-kill test passed with
  `reclaimed = 0`: it had killed an idle worker, so it never exercised crash recovery.
  Making the test freeze the worker until it held jobs turned a test that always passed
  into one that proves something.
- **Correlate before you blame.** At 50 streams, identical runs ranged from p95 159 ms to
  2 s. Recording every container's CPU on every run showed the load generator's CPU
  explained it (ρ = 0.94), and ruled out the suspect I had in mind (Redis log rewrites,
  ρ = 0.08).
- **Measure the claim you're about to make.** I expected the reconnect fix to cut the gap
  after an ingest restart from ~9 s to ~5 s. Measured, it went to ~8 s; ingest's logs
  showed the rest was its own restart. The docs say 8 s.
- An integration test caught a real timing bug: the replayer started its clock *before*
  the first connection, so a slow handshake made it skip the first packets as if they'd
  been lost in an outage. It failed only about one run in three. Running it in a loop and
  logging *which* window was missing (start sample 96, not 0) pointed straight at it.
- A model can fail for honest reasons. Within-subject EEGNet scored chance (34.7%). Before
  calling it a bug I checked the evidence: training loss stayed at ln 3 (uniform guessing),
  predictions collapsed onto one class, and each person has only ~130 windows. The same
  code reaches 46% across subjects. The lesson: tiny data needs either a low-capacity model
  (CSP+LDA gets 50 to 54%) or fine-tuning a pretrained one.
- Measure before optimizing. The obvious fix for memory pressure during training was a
  smaller batch, but measuring showed the process used the same ~1.5 GB at batch 16 and
  64, so batch size was not the lever (and changing it mid-experiment would have made
  the folds incomparable). Making the run resumable per epoch was the real fix.
- Don't trust a guess about a system you can test in a minute. Whether Redis's consumer
  group counters stay correct when `MAXLEN` trims entries decided the whole loss-accounting
  design, so I checked it against a real Redis 7.4 with exact numbers (17 skipped, 3
  pending trimmed) before writing any worker code.
- One benchmark run is not a result. Identical 10-stream runs differed by nearly 4x at p99.
  Grouping the slow windows by time showed they came in bursts where *every* stage slowed
  down at once, which points at the host (CPU taken away from the Docker VM), not the code.
- Check what is actually running. The first hot-swap test through Docker "failed": the
  worker container was still an image built before hot-swap existed, because
  `docker compose up` reuses images. The quickstart now says `--build`.
- A flaky count is often a race in the test, not the code. An end-to-end test briefly saw
  76 predictions for "73" windows: it had counted the windows before ingest finished
  flushing the session. Waiting for the session's `ended` status fixed it; the code had
  delivered and stored each window exactly once.
- Test against the real failure, not only the mock. The reconnect logic passed its unit
  tests with a fake socket; only restarting the real API showed the 19 s hang, which came
  from nginx and a missing connect timeout, not from the backoff logic.
- Screenshots are a test too. Looking at the first one showed "0 streaming" while a
  session was streaming: the API counted sessions with status `connected`, but ingest
  writes `streaming`. Every test had passed because none checked that number.

## Repository layout

| Path | Purpose |
|---|---|
| `services/common` | `neurostream_common`: schemas, sequence tracking, windowing, codecs, shared by services **and** `ml/` |
| `services/replayer` | The simulated device: streams EDF recordings at real-time rate with fault injection; HTTP service (`serve`) or command line |
| `services/ingest` | WebSocket ingest, validation, gap/duplicate detection → Redis Streams |
| `services/worker` | Stateless inference workers: batched ONNX inference via a Redis consumer group, reclaiming, dead letters, loss accounting |
| `services/api` | REST + WebSocket API, Postgres persistence (SQLAlchemy Core + Alembic), model hot-swap |
| `dashboard/` | React + TypeScript + Vite live dashboard (canvas charts, no chart library), served by nginx; Vitest + Playwright tests; demo recorder |
| `ml/` | CSP+LDA baseline, EEGNet training, subject-wise evaluation, ONNX export |
| `scripts/` | Cross-platform helpers (Python, so they work on Windows): data download, latency, load, capacity and fault tests, charts, demo GIF |
| `tests/` | `unit/` and `integration/` pytest suites |
| `models/` | Exported ONNX models + model cards (each ~30 KB, committed so workers run without training) |
| `benchmarks/results/` | Raw results (JSON) of the latency, load, capacity and fault runs, summarized in `docs/BENCHMARKS.md` |
| `docs/` | Dataset notes, model results, benchmarks, images |

## License

[MIT](LICENSE)
