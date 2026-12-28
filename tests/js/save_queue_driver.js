// SYNTHETIC_FIXTURE test driver for gui_static/save_queue.js (run by tests/test_review_gui.py).
// Usage: node save_queue_driver.js '<json spec>'
// spec: {queue, base, folderKey, storageFile, steps: [{op: "send", kind, clipId, body} | {op: "ping"}]}
// The browser storage is a stub kept in storageFile between runs. Prints one JSON line.
"use strict";
const fs = require("fs");

const spec = JSON.parse(process.argv[2]);
const { createSaveQueue } = require(spec.queue);

const data = fs.existsSync(spec.storageFile) ? JSON.parse(fs.readFileSync(spec.storageFile, "utf8")) : {};
const storage = {
  get length() { return Object.keys(data).length; },
  key(i) { return Object.keys(data)[i] ?? null; },
  getItem(k) { return k in data ? data[k] : null; },
  setItem(k, v) { data[k] = String(v); },
  removeItem(k) { delete data[k]; },
};

(async () => {
  const q = createSaveQueue({ fetch, storage, base: spec.base, folderKey: spec.folderKey, timeoutMs: 2000 });
  const results = [];
  for (const step of spec.steps) {
    if (step.op === "send") {
      const r = await q.send(step.kind, step.clipId, step.body);
      results.push({ op: "send", status: r.status, error: r.error || null });
    } else {
      const r = await q.ping();
      results.push({ op: "ping", online: r.online, mismatch: r.mismatch,
        flushed: r.flushed.map((f) => ({ clip_id: f.entry.clip_id, status: f.result.status })) });
    }
  }
  fs.writeFileSync(spec.storageFile, JSON.stringify(data));
  const entries = q.entries().map((e) => ({ kind: e.kind, clip_id: e.clip_id, refused: e.refused }));
  console.log(JSON.stringify({ results, entries, online: q.online, saved: q.lastSaved !== null }));
})().catch((e) => { console.error(e); process.exit(1); });
