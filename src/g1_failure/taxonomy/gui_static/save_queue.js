/* Save queue for the review GUI.
 *
 * Every save goes through send(). When the server cannot be reached the request body is kept in
 * browser storage (one entry per folder, kind and clip) and sent again by flush() once ping()
 * sees the same judge folder's server again. The server validates every resent save with the
 * usual sheet rules; a refused entry stays in storage, marked, and is not retried on its own.
 * Used by index.html and, with a stub storage, by the tests (node).
 */
(function (root) {
  "use strict";
  const PATHS = { save: "/api/save", outcome: "/api/outcome" };

  function createSaveQueue(opts) {
    const fetchFn = opts.fetch;
    const storage = opts.storage;
    const base = opts.base || "";
    const folderKey = opts.folderKey;
    const timeoutMs = opts.timeoutMs || 4000;
    const onState = opts.onState || (() => {});
    const prefix = `g1-review-pending:${folderKey}:`;
    const q = { online: true, mismatch: false, lastSaved: null, flushing: false };

    const keyOf = (kind, clipId) => `${prefix}${kind}:${clipId}`;
    function read(key) {
      try { return JSON.parse(storage.getItem(key)); } catch (e) { return null; }
    }
    q.entries = () => {
      const out = [];
      try {
        for (let i = 0; i < storage.length; i++) {
          const key = storage.key(i);
          if (key && key.startsWith(prefix)) { const e = read(key); if (e) out.push(e); }
        }
      } catch (e) { /* storage unavailable: nothing kept */ }
      return out.sort((a, b) => a.at - b.at);
    };
    q.entry = (kind, clipId) => read(keyOf(kind, clipId));
    q.stash = (kind, clipId, body, refused) => {
      try {
        storage.setItem(keyOf(kind, clipId), JSON.stringify(
          { kind, clip_id: clipId, body, at: Date.now(), refused: refused || null }));
        return true;
      } catch (e) { return false; }
    };
    q.drop = (kind, clipId) => { try { storage.removeItem(keyOf(kind, clipId)); } catch (e) { /* ignore */ } };

    async function request(path, init) {
      const ctrl = typeof AbortController === "function" ? new AbortController() : null;
      const timer = ctrl ? setTimeout(() => ctrl.abort(), timeoutMs) : null;
      try { return await fetchFn(base + path, ctrl ? { ...init, signal: ctrl.signal } : init); }
      finally { if (timer) clearTimeout(timer); }
    }
    function setOnline(value) { if (q.online !== value) { q.online = value; onState(q); } }
    // All posts run one at a time, so an older kept entry is never sent after a newer save.
    let chain = Promise.resolve();
    function locked(fn) { const p = chain.then(fn, fn); chain = p.catch(() => {}); return p; }

    // One save. Returns {status: "saved", out} | {status: "refused", error, out} |
    // {status: "stashed"} (kept in storage) | {status: "lost"} (storage unavailable too).
    q.send = (kind, clipId, body) => locked(() => sendNow(kind, clipId, body));
    async function sendNow(kind, clipId, body) {
      if (q.mismatch) {  // another folder's server answers on this address: never post to it
        const kept = q.stash(kind, clipId, body);
        onState(q);
        return { status: kept ? "stashed" : "lost", error: "different judge folder" };
      }
      let res, out;
      try {
        res = await request(PATHS[kind], {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
        out = await res.json();
      } catch (e) {
        const kept = q.stash(kind, clipId, body);
        setOnline(false); onState(q);
        return { status: kept ? "stashed" : "lost", error: String(e) };
      }
      setOnline(true);
      if (!res.ok) return { status: "refused", error: (out && out.error) || `HTTP ${res.status}` };
      if (kind === "outcome" && !out.ok) return { status: "refused", error: out.errors.join(" / "), out };
      q.drop(kind, clipId);
      q.lastSaved = new Date();
      onState(q);
      return { status: "saved", out };
    }

    // Send every kept entry, oldest first. Stops at the first network failure.
    q.flush = async () => {
      if (q.flushing || q.mismatch) return [];
      q.flushing = true;
      const done = [];
      try {
        for (const e of q.entries()) {
          if (e.refused) continue;
          const r = await locked(async () => {
            // A save made meanwhile replaced or removed this entry: nothing left to send.
            const now = q.entry(e.kind, e.clip_id);
            if (!now || now.at !== e.at || now.refused) return null;
            const sent = await sendNow(e.kind, e.clip_id, e.body);
            if (sent.status === "refused") q.stash(e.kind, e.clip_id, e.body, sent.error);
            return sent;
          });
          if (r === null) continue;
          if (r.status === "stashed" || r.status === "lost") break;
          done.push({ entry: e, result: r });
        }
      } finally { q.flushing = false; onState(q); }
      return done;
    };

    // Connection check. A server for a different judge folder counts as disconnected.
    q.ping = async () => {
      let info;
      try {
        const res = await request("/api/health", { method: "GET" });
        info = await res.json();
      } catch (e) {
        setOnline(false);
        return { online: false, mismatch: false, flushed: [] };
      }
      q.mismatch = info.folder_key !== folderKey;
      setOnline(!q.mismatch);
      onState(q);
      if (q.mismatch) return { online: false, mismatch: true, flushed: [] };
      const waiting = q.entries().some((e) => !e.refused);
      return { online: true, mismatch: false, flushed: waiting ? await q.flush() : [] };
    };
    return q;
  }

  const api = { createSaveQueue };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.SaveQueue = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
