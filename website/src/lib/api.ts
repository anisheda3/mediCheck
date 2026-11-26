import type { CheckResult, ShowcaseIndex, Settings } from "./types";

const DATA = `${import.meta.env.BASE_URL}data`;

// ------------------------------------------------------------------ showcase (static files, works without any backend)
let indexPromise: Promise<ShowcaseIndex> | null = null;
export function loadIndex(): Promise<ShowcaseIndex> {
  indexPromise ??= fetch(`${DATA}/index.json`).then((r) => r.json());
  return indexPromise;
}
export async function loadShowcase(id: string): Promise<CheckResult> {
  const r = await fetch(`${DATA}/claims/${id}.json`);
  if (!r.ok) throw new Error(`no showcase result for claim ${id}`);
  return r.json();
}
let resultsPromise: Promise<any> | null = null;
export function loadResults(): Promise<any> {
  resultsPromise ??= fetch(`${DATA}/results.json`).then((r) => r.json());
  return resultsPromise;
}
export const normClaim = (s: string) => s.replace(/\s+/g, " ").trim().toLowerCase().replace(/[ .!?]+$/, "");

// ------------------------------------------------------------------ live backend (FastAPI on Colab, see Claim_Checker_app/api)
const KEY = "claimchecker.api";
export function getApiBase(): string {
  const q = new URLSearchParams(window.location.search).get("api");
  if (q) { try { localStorage.setItem(KEY, q); } catch {} return q.replace(/\/+$/, ""); }
  try { return (localStorage.getItem(KEY) || "").replace(/\/+$/, ""); } catch { return ""; }
}
export function setApiBase(url: string) {
  try { url ? localStorage.setItem(KEY, url.replace(/\/+$/, "")) : localStorage.removeItem(KEY); } catch {}
}

export interface Health { ok: boolean; model: string; cached: { judge: number; evidence: number }; threshold: number;
  options: Record<string, (string | number)[]>; defaults: Settings }
export async function health(base: string, signal?: AbortSignal): Promise<Health> {
  const r = await fetch(`${base}/api/health`, { signal });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  if (!(r.headers.get("content-type") ?? "").includes("json")) throw new Error("that link answers with a web page, not the API");
  return r.json();
}

export type ApiEvent = { name: string; data: any };

/** POST and read a Server-Sent-Events stream (EventSource cannot POST), calling onEvent for each event. */
export async function streamPost(url: string, body: unknown, onEvent: (e: ApiEvent) => void, signal?: AbortSignal) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal });
  if (!r.ok || !r.body) {
    let msg = `HTTP ${r.status}`;
    try { msg = (await r.json()).detail ?? msg; } catch {}
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  const reader = r.body.getReader(); const dec = new TextDecoder(); let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i: number;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, i); buf = buf.slice(i + 2);
      let name = "message", data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event: ")) name = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      if (data) onEvent({ name, data: JSON.parse(data) });
    }
  }
}
