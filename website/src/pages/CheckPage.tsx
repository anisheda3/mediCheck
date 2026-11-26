import { useEffect, useMemo, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { ArrowRight, BookOpenText, FlaskConical, Library, Loader2, Radio, Search, Sparkles } from "lucide-react";
import { normClaim } from "../lib/api";
import type { Health } from "../lib/api";
import type { IndexClaim, Settings, ShowcaseIndex } from "../lib/types";
import { useChecker } from "../lib/useChecker";
import { Pipeline } from "../components/Pipeline";
import { VerdictCard } from "../components/VerdictCard";
import { AbstractCard } from "../components/AbstractCard";
import { ClaimBrowser } from "../components/ClaimBrowser";
import { ApprovalModal } from "../components/ApprovalModal";

export function CheckPage({ index, base, status, settings, reportTo, openConnect, initialId }: {
  index: ShowcaseIndex | null; base: string; status: Health | null; settings: Settings; reportTo: string; openConnect: () => void; initialId?: string;
}) {
  const c = useChecker();
  const [text, setText] = useState("");
  const [mode, setMode] = useState<"check" | "search">("check");
  const [notice, setNotice] = useState<string | null>(null);
  const [browse, setBrowse] = useState(false);
  const live = !!(base && status);
  const byText = useMemo(() => new Map((index?.claims ?? []).map((x) => [normClaim(x.claim), x])), [index]);
  const byId = useMemo(() => new Map((index?.claims ?? []).map((x) => [x.id, x])), [index]);

  const runShowcase = (x: IndexClaim) => { setText(x.claim); setNotice(null); c.showcase(x.id); scrollToResult(); };
  const submit = (t = text, m = mode) => {
    const q = t.trim(); if (q.length < 3) return; setNotice(null);
    if (live) { c.live(base, m === "search" ? `Find papers about ${q}` : q, settings, reportTo); scrollToResult(); return; }
    if (m === "search") { setNotice("Searching the corpus runs on the live backend. Connect it (top right), or try one of the claims below."); return; }
    const hit = byText.get(normClaim(q));
    if (hit) return runShowcase(hit);
    setNotice("This claim isn't one of the 300 pre-computed test claims. Connect the live Colab backend to check any new claim, or pick a claim below.");
  };
  useEffect(() => { if (initialId && byId.get(initialId)) runShowcase(byId.get(initialId)!); }, [initialId, byId]);

  const r = c.result;
  const hits = r?.hits ?? [];
  const goldDocs = new Set(r?.gold?.evidence_docs ?? []);
  return (
    <div>
      {/* ---------------------------------------------------------------- hero */}
      <section className="relative overflow-hidden">
        <div className="absolute inset-0 grid-bg opacity-60 [mask-image:radial-gradient(ellipse_at_top,black_30%,transparent_75%)]" />
        <div className="relative mx-auto max-w-4xl px-4 pt-14 sm:pt-20 pb-10 text-center">
          <motion.p initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}
            className="inline-flex items-center gap-2 rounded-full px-3 py-1 text-xs font-medium panel">
            <FlaskConical size={13} style={{ color: "var(--color-accent)" }} /> Multi-agent RAG · fine-tuned Qwen3-4B judge · 78.7% on held-out claims
          </motion.p>
          <motion.h1 initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.05 }}
            className="mt-5 text-4xl sm:text-6xl font-extrabold tracking-tight leading-[1.05]">
            Does the research <span className="bg-gradient-to-r from-indigo-400 via-violet-400 to-fuchsia-400 bg-clip-text text-transparent">back it up?</span>
          </motion.h1>
          <motion.p initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.12 }} className="mt-4 text-lg ink-2 max-w-2xl mx-auto">
            Type a health or science claim. Five agents search 5,183 research abstracts, highlight the evidence, judge it, and
            tell you whether the science <b>supports</b> it, <b>contradicts</b> it, or <b>doesn't say</b> — quoting the papers word for word.
          </motion.p>

          {/* claim box */}
          <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.18 }} className="mt-8 panel p-2 text-left glow">
            <div className="flex gap-1 p-1">
              {(["check", "search"] as const).map((m) => (
                <button key={m} onClick={() => setMode(m)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition ${mode === m ? "bg-[var(--color-accent)] text-white" : "ink-2 hover:text-[var(--ink)]"}`}>
                  {m === "check" ? <Sparkles size={14} /> : <Search size={14} />}{m === "check" ? "Check a claim" : "Find papers"}
                </button>
              ))}
              <span className={`ml-auto hidden sm:inline-flex items-center gap-1.5 text-xs px-2 ${live ? "" : "ink-3"}`} style={live ? { color: "var(--color-support)" } : undefined}>
                <Radio size={13} /> {live ? "live backend" : "showcase mode"}
              </span>
            </div>
            <div className="flex items-end gap-2 p-1">
              <textarea value={text} onChange={(e) => setText(e.target.value)} rows={2}
                onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(); } }}
                placeholder={mode === "check" ? "e.g. Dexamethasone decreases risk of postoperative bleeding." : "e.g. pioglitazone and cancer risk"}
                className="flex-1 resize-none bg-transparent px-3 py-2 text-[17px] outline-none placeholder:text-[var(--ink-3)]" />
              <button onClick={() => submit()} disabled={c.running}
                className="inline-flex items-center gap-2 rounded-xl px-5 py-3 font-semibold text-white bg-[var(--color-accent)] hover:brightness-110 disabled:opacity-60 transition">
                {c.running ? <Loader2 size={17} className="animate-spin" /> : <ArrowRight size={17} />}{mode === "check" ? "Check" : "Search"}
              </button>
            </div>
          </motion.div>
          <AnimatePresence>{notice && (
            <motion.p initial={{ opacity: 0, y: -4 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} className="mt-3 text-sm ink-2">
              {notice} {!live && <button onClick={openConnect} className="underline font-medium" style={{ color: "var(--color-accent)" }}>Connect backend</button>}
            </motion.p>)}
          </AnimatePresence>

          {/* examples */}
          <div className="mt-7 space-y-3">
            <div className="flex flex-wrap justify-center gap-2">
              {index?.featured.map((f) => { const x = byId.get(f.id); return x && (
                <button key={f.id} onClick={() => (live ? (setText(x.claim), submit(x.claim, "check")) : runShowcase(x))} title={f.why}
                  className="max-w-xs truncate rounded-full px-3 py-1.5 text-sm panel hover:border-[var(--color-accent)] transition">{x.claim}</button>); })}
            </div>
            <div className="flex flex-wrap justify-center items-center gap-2 text-sm">
              <button onClick={() => setBrowse(true)} className="inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 font-medium panel-2 border line hover:border-[var(--color-accent)]">
                <Library size={14} /> Browse all 300 test claims
              </button>
              <span className="ink-3">· new claims, live:</span>
              {index?.external.slice(0, 3).map((q) => (
                <button key={q} onClick={() => { setText(q); live ? submit(q, "check") : openConnect(); }}
                  className="max-w-[16rem] truncate rounded-full px-3 py-1.5 border border-dashed line ink-2 hover:text-[var(--ink)]">{q}</button>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* ---------------------------------------------------------------- result */}
      <section id="result" className="mx-auto max-w-6xl px-4 pb-20 space-y-5 scroll-mt-20">
        {(r || c.running || c.error) && <Pipeline stages={c.stages} times={r?.times} />}
        {c.error && <div className="panel p-4 text-sm" style={{ borderColor: "var(--color-contradict)" }}><b>Something went wrong:</b> {c.error}</div>}
        {r && r.route === "check" && (
          <div className="grid lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] gap-5 items-start">
            <div className="space-y-4 lg:sticky lg:top-20">
              <div className="panel p-5">
                <p className="text-xs font-semibold uppercase tracking-[0.14em] ink-3">Claim</p>
                <p className="mt-1.5 text-xl font-semibold leading-snug">{r.claim}</p>
              </div>
              <VerdictCard r={r} live={live} emailStatus={c.email}
                onEmail={() => c.live(base, "Email that report to the editor.", settings, reportTo, true)} />
            </div>
            <div className="space-y-4">
              <div className="flex items-baseline justify-between">
                <h2 className="text-sm font-semibold uppercase tracking-[0.14em] ink-3 flex items-center gap-2"><BookOpenText size={15} /> What the agents read</h2>
                <p className="text-xs ink-3 hidden sm:block">sentence tint = evidence score · <b>QUOTED</b> = picked by the evidence agent · <b>GOLD</b> = expert evidence</p>
              </div>
              {hits.length === 0 && [0, 1, 2].map((i) => <div key={i} className="panel h-40 shimmer" />)}
              {hits.map((h, i) => (
                <AbstractCard key={h.doc_id} hit={h} rank={i} evidence={r.evidence?.[h.doc_id]} probs={r.judge?.[h.doc_id]}
                  decisive={r.decision?.decisive_doc === h.doc_id} goldSents={r.gold?.sentences?.[h.doc_id]} isGoldDoc={goldDocs.has(h.doc_id)}
                  readMode={r.settings?.read ?? settings.read} />
              ))}
            </div>
          </div>
        )}
        {r && r.route === "search" && (
          <div className="panel p-5">
            <h2 className="font-semibold">Abstracts about “{r.claim}”</h2>
            <ol className="mt-3 divide-y line">
              {(r.results ?? []).map((h, i) => (
                <li key={h.doc_id} className="py-3 flex gap-3"><span className="mono ink-3 text-sm">{i + 1}</span>
                  <div><p className="font-medium">{h.title}</p><p className="text-xs ink-3 mono">[{h.doc_id}] · score {h.score}</p></div></li>
              ))}
              {!r.results && <li className="py-6 shimmer rounded" />}
            </ol>
          </div>
        )}
      </section>

      <ClaimBrowser open={browse} onClose={() => setBrowse(false)} claims={index?.claims ?? []} onPick={(id) => runShowcase(byId.get(id)!)} />
      <ApprovalModal draft={c.draft} onDecide={(d) => c.decide(base, d)} />
    </div>
  );
}

function scrollToResult() {
  setTimeout(() => document.getElementById("result")?.scrollIntoView({ behavior: "smooth", block: "start" }), 120);
}
