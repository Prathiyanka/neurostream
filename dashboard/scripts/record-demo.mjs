// Record the dashboard demo as PNG frames: a real session, then a worker killed while it
// holds unacknowledged jobs, its jobs reclaimed by the other worker, predictions going on.
// Uses Playwright's own headless Chromium (scriptable, light), not a desktop browser.
//
//   docker compose up -d --wait --scale worker=2
//   node dashboard/scripts/record-demo.mjs --out <frames dir>     (from the repo root)
//   python scripts/make_gif.py <frames dir> docs/images/demo.gif
//
// Needs the dataset (a recorded subject), Docker, and `npx playwright install chromium`.

import { execFile, execFileSync } from "node:child_process";
import { promisify } from "node:util";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { chromium } from "@playwright/test";

const arg = (name, fallback) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : fallback;
};
const OUT = arg("out", "demo-frames");
const URL = arg("url", "http://localhost:8080");
const API = arg("api", "http://localhost:8000");
const PYTHON = arg("python", process.platform === "win32" ? ".venv/Scripts/python" : ".venv/bin/python");
const BACKGROUND = Number(arg("background", "9"));
const SUBJECT = arg("subject", "1"); // fold-0 held-out: the served model never trained on it
const WARMUP_S = Number(arg("warmup", "35")); // fill the charts before recording
const BEFORE_S = Number(arg("before", "6")); // recorded seconds before the kill
const AFTER_S = Number(arg("after", "24")); // after: "lost" shows once 5 s of heartbeats are missed

const sh = (cmd, args) => execFileSync(cmd, args, { encoding: "utf8" }).trim();
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** Freeze a worker until it holds unacknowledged jobs, then kill it (the same function
 * as the worker_kill fault scenario: scripts/kill_worker.py). Asynchronous on purpose: a
 * synchronous call blocks Node's event loop, so screencast frames go unacknowledged and
 * Chromium stops sending them; the first recording froze for 4 s during the kill. */
async function killWorkerHoldingJobs() {
  const { stdout } = await promisify(execFile)(PYTHON, ["scripts/kill_worker.py"], { encoding: "utf8" });
  return JSON.parse(stdout);
}

/** Background load: with one session there are only 2 jobs/s, so a worker almost never
 * holds one at the moment it is frozen. Synthetic sessions through the same API make it
 * 20 jobs/s, as in the fault test; the system panel shows them as streaming. */
async function startBackground(n) {
  const ids = [];
  for (let i = 0; i < n; i++) {
    const res = await fetch(`${API}/sessions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ synthetic: true, speed: 1, max_seconds: 180 }),
    });
    if (!res.ok) throw new Error(`POST /sessions: ${res.status} ${await res.text()}`);
    ids.push((await res.json()).id);
  }
  return ids;
}

mkdirSync(OUT, { recursive: true });
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 1 });
await page.goto(URL);
await page.getByTestId("connection").filter({ hasText: "Live" }).waitFor({ timeout: 30_000 });

await page.getByRole("button", { name: "Recorded EEG" }).click();
await page.getByLabel("Subject (1–109)").fill(SUBJECT);
await page.getByLabel("Speed").selectOption("1");
await page.getByLabel("Duration").selectOption("5");
await page.getByRole("button", { name: "Start session" }).click();
await page.locator(".session.active").waitFor({ timeout: 15_000 });
const background = await startBackground(BACKGROUND);
console.log(`session started (+${background.length} background); warming up ${WARMUP_S} s`);
await sleep(WARMUP_S * 1000);

// Chromium's screencast (DevTools protocol) streams a JPEG each time the page repaints,
// with its timestamp. Full-page screenshots took ~2.7 s each here (a canvas redrawn at
// 40 Hz, with 10 streams loading the CPU), so they could not give real-time frames.
// make_gif.py resamples these by timestamp, so the GIF plays in real time.
const cdp = await page.context().newCDPSession(page);
let frame = 0;
let tFirst = null;
cdp.on("Page.screencastFrame", async ({ data, metadata, sessionId }) => {
  tFirst ??= metadata.timestamp;
  const ms = Math.round((metadata.timestamp - tFirst) * 1000);
  writeFileSync(join(OUT, `f${String(frame++).padStart(5, "0")}_${String(ms).padStart(7, "0")}.jpg`),
    Buffer.from(data, "base64"));
  await cdp.send("Page.screencastFrameAck", { sessionId }).catch(() => {});
});
await cdp.send("Page.startScreencast", { format: "jpeg", quality: 85, maxWidth: 1440, maxHeight: 1000 });
const tStart = Date.now();
await sleep(BEFORE_S * 1000);
const killStartMs = Date.now() - tStart;
const killed = await killWorkerHoldingJobs();
console.log(`killed worker ${killed.killed} holding ${killed.jobs_held_when_killed} job(s), attempt ${killed.pause_attempts}`);
// When the kill started and when it landed, in ms after the screencast started (wall clock).
writeFileSync(join(OUT, "kill.json"), JSON.stringify({ ...killed, start_ms: killStartMs, done_ms: Date.now() - tStart }));
await sleep(AFTER_S * 1000);
await cdp.send("Page.stopScreencast");
console.log(`wrote ${frame} frames to ${OUT}`);

await page.locator(".session.active").getByRole("button", { name: "Stop" }).click();
for (const id of background) await fetch(`${API}/sessions/${id}`, { method: "DELETE" });
await browser.close();
// Bring the killed worker back so the stack is left as it was.
sh("docker", ["compose", "up", "-d", "--scale", "worker=2"]);
