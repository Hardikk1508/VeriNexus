import { auth } from "./firebase";

const BASE = import.meta.env.VITE_API_BASE || "";

async function authHeaders() {
  const token = auth?.currentUser ? await auth.currentUser.getIdToken() : "";
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export async function getHealth() {
  const r = await fetch(`${BASE}/api/health`);
  if (!r.ok) throw new Error(`health ${r.status}`);
  return r.json();
}

export async function uploadDocument(sessionId, file) {
  const fd = new FormData();
  fd.append("session_id", sessionId);
  fd.append("file", file);
  const r = await fetch(`${BASE}/api/upload`, {
    method: "POST",
    body: fd,
    headers: await authHeaders(),
  });
  if (!r.ok) throw new Error(`upload ${r.status}`);
  return r.json();
}

export async function listRuns(limit = 25) {
  const r = await fetch(`${BASE}/api/runs?limit=${limit}`, { headers: await authHeaders() });
  if (!r.ok) throw new Error(`runs ${r.status}`);
  return r.json();
}

/**
 * Stream a research run. Returns (a Promise of) an abort function.
 * onStage(label, payload) fires per pipeline step; onDone(result) at the end.
 */
export async function streamResearch(query, { sessionId = "", uploads = 0, onStage, onDone, onError }) {
  const params = new URLSearchParams({ q: query });
  if (sessionId) params.set("session_id", sessionId);
  // How many PDFs the page shows attached; the server checks it still has them.
  if (uploads) params.set("uploads", String(uploads));
  // EventSource can't send custom headers, so the ID token rides along as a
  // query param — the backend accepts it there for this one endpoint.
  if (auth?.currentUser) {
    params.set("token", await auth.currentUser.getIdToken());
  }

  const es = new EventSource(`${BASE}/api/research/stream?${params}`);

  const parse = (e) => {
    try {
      return JSON.parse(e.data);
    } catch {
      return { raw: e.data };
    }
  };

  // Named events emitted by the backend pipeline.
  ["plan", "research", "draft", "decompose", "verify", "score", "stage"].forEach((name) =>
    es.addEventListener(name, (e) => onStage?.(name, parse(e)))
  );

  es.addEventListener("done", (e) => {
    onDone?.(parse(e));
    es.close();
  });

  // Fires both for the backend's own "error" event (which carries a message,
  // and sometimes a code) and for a dropped connection (no data).
  es.addEventListener("error", (e) => {
    const data = e.data ? parse(e) : {};
    onError?.(data.message || "", data.code || "");
    es.close();
  });

  // Fallback for unnamed messages.
  es.onmessage = (e) => {
    const d = parse(e);
    if (d.answer !== undefined) {
      onDone?.(d);
      es.close();
    } else {
      onStage?.(d.step || "stage", d);
    }
  };

  return () => es.close();
}
