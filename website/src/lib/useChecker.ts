import { useCallback, useRef, useState } from "react";
import { loadShowcase, streamPost, type ApiEvent } from "./api";
import type { CheckResult, Draft, Settings, Stage } from "./types";

export type StageState = "idle" | "active" | "done" | "skipped";
export const STAGES: Stage[] = ["retrieval", "evidence", "judge", "decision", "explanation"];
const idle = (): Record<Stage, StageState> =>
  ({ route: "idle", retrieval: "idle", evidence: "idle", judge: "idle", decision: "idle", explanation: "idle", final: "idle" });
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const newThread = () => `web-${Math.random().toString(36).slice(2, 10)}`;

/** The page's state machine: one claim at a time, shown stage by stage (live stream or a replay of the showcase result). */
export function useChecker() {
  const [result, setResult] = useState<CheckResult | null>(null);
  const [stages, setStages] = useState(idle());
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [email, setEmail] = useState<string | null>(null);
  const run = useRef(0);
  const thread = useRef(newThread());
  const abort = useRef<AbortController | null>(null);

  const mark = (s: Stage, v: StageState) => setStages((p) => ({ ...p, [s]: v }));

  const reset = () => { run.current++; abort.current?.abort(); setResult(null); setStages(idle()); setError(null); setDraft(null); setEmail(null); };

  /** Replay a pre-computed result with the same rhythm as a live run. */
  const showcase = useCallback(async (id: string) => {
    reset(); const me = run.current; setRunning(true);
    try {
      const full = await loadShowcase(id);
      const step = async (s: Stage, patch: Partial<CheckResult>, ms: number) => {
        if (run.current !== me) throw new Error("cancelled");
        mark(s, "active"); await sleep(ms);
        if (run.current !== me) throw new Error("cancelled");
        setResult((r) => ({ ...(r ?? { route: "check", claim: full.claim, source: "showcase" }), ...patch })); mark(s, "done");
      };
      setResult({ route: "check", claim: full.claim, gold: full.gold, settings: full.settings, source: "showcase" });
      await step("retrieval", { hits: full.hits }, 450);
      await step("evidence", { evidence: full.evidence }, 650);
      await step("judge", { judge: full.judge }, 600);
      await step("decision", { decision: full.decision }, 400);
      if (full.explanation) await step("explanation", { explanation: full.explanation }, 450); else mark("explanation", "skipped");
    } catch (e: any) { if (e.message !== "cancelled") setError(e.message); }
    if (run.current === me) setRunning(false);
  }, []);

  const apply = (e: ApiEvent, claimText: string) => {
    const d = e.data;
    switch (e.name) {
      case "route":
        if (d.route === "email") break;            // "email that report": keep the result on screen, an approval follows
        setResult({ route: d.route, claim: d.claim || claimText, gold: d.gold, source: "live", times: {} });
        if (d.route === "search") (["evidence", "judge", "decision", "explanation"] as Stage[]).forEach((s) => mark(s, "skipped"));
        mark("retrieval", "active"); break;
      case "retrieval": setResult((r) => r && { ...r, hits: d.hits, times: { ...r.times, retrieval: d.t } }); mark("retrieval", "done"); mark("evidence", "active"); break;
      case "evidence": setResult((r) => r && { ...r, evidence: d.evidence, times: { ...r.times, evidence: d.t } }); mark("evidence", "done"); mark("judge", "active"); break;
      case "judge": setResult((r) => r && { ...r, judge: d.judge, times: { ...r.times, judge: d.t } }); mark("judge", "done"); mark("decision", "active"); break;
      case "decision": setResult((r) => r && { ...r, decision: d, times: { ...r.times, decision: d.t } }); mark("decision", "done"); mark("explanation", "active"); break;
      case "explanation": setResult((r) => r && { ...r, explanation: d, times: { ...r.times, explanation: d.t } }); mark("explanation", "done"); break;
      case "search": setResult((r) => r && { ...r, results: d.results }); mark("retrieval", "done"); break;
      case "approval_required": setDraft(d.draft); break;
      case "email": setEmail(d.status); setDraft(null); break;
      case "error": setError(d.message); break;
      case "done": setStages((p) => Object.fromEntries(Object.entries(p).map(([k, v]) => [k, v === "active" ? "skipped" : v])) as any); break;
    }
  };

  /** Run a message through the live backend, streaming each agent step. */
  const live = useCallback(async (base: string, text: string, settings: Settings, reportTo: string, keepThread = false) => {
    if (!keepThread) { reset(); thread.current = newThread(); } else { setError(null); setEmail(null); }
    const me = run.current; const ac = new AbortController(); abort.current = ac; setRunning(true);
    if (!keepThread) mark("route", "active");
    try {
      await streamPost(`${base}/api/check`, { text, thread_id: thread.current, settings, report_to: reportTo },
        (e) => { if (run.current === me) apply(e, text); }, ac.signal);
    } catch (e: any) { if (e.name !== "AbortError") setError(e.message); }
    if (run.current === me) setRunning(false);
  }, []);

  /** Human-in-the-loop: approve or reject the paused high-risk action. */
  const decide = useCallback(async (base: string, decision: "approve" | "reject") => {
    try {
      await streamPost(`${base}/api/approve`, { thread_id: thread.current, decision }, (e) => apply(e, ""));
    } catch (e: any) { setError(e.message); }
  }, []);

  return { result, stages, running, error, draft, email, showcase, live, decide, reset, setError };
}
