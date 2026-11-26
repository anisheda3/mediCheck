import { useEffect, useMemo, useState } from "react";
import { motion } from "motion/react";
import { ArrowLeftRight } from "lucide-react";
import { loadShowcase } from "../lib/api";
import type { CheckResult, ShowcaseIndex } from "../lib/types";
import { VERDICT } from "../lib/verdict";

/** SciFact's twin claims: the same abstract, opposite directions — the case the contrastive fine-tuning was built for. */
export function TwinsPage({ index, open }: { index: ShowcaseIndex | null; open: (id: string) => void }) {
  const byId = useMemo(() => new Map((index?.claims ?? []).map((x) => [x.id, x])), [index]);
  const score = (p: [string, string]) => -(Number(!!byId.get(p[0])?.correct) + Number(!!byId.get(p[1])?.correct));
  const pairs = [...(index?.twins ?? [])].sort((p, q) => score(p) - score(q));   // pairs it gets right first
  const both = pairs.filter(([a, b]) => byId.get(a)?.correct && byId.get(b)?.correct).length;
  return (
    <div className="mx-auto max-w-6xl px-4 py-12">
      <p className="text-xs font-semibold uppercase tracking-[0.14em]" style={{ color: "var(--color-accent)" }}>Twin claims</p>
      <h1 className="mt-2 text-3xl sm:text-4xl font-extrabold tracking-tight">Same paper, opposite claims</h1>
      <p className="mt-3 max-w-3xl ink-2">
        SciFact's experts wrote many false claims by flipping a true one: <i>"X increases Y"</i> becomes <i>"X decreases Y"</i>,
        checked against the same abstract. Untuned models tend to give both twins the same answer. Our judge was fine-tuned on
        exactly this contrast (each training claim plus a negated copy with the label flipped), so it has to read the direction.
      </p>
      <div className="mt-6 inline-flex items-center gap-3 panel px-4 py-3">
        <span className="text-3xl font-extrabold">{both}/{pairs.length}</span>
        <span className="text-sm ink-2">twin pairs in the test set where the system gets <b>both</b> claims right</span>
      </div>
      <div className="mt-8 grid gap-4">
        {pairs.map(([a, b], i) => <TwinRow key={`${a}-${b}`} a={a} b={b} i={i} byId={byId} open={open} />)}
      </div>
    </div>
  );
}

function TwinRow({ a, b, i, byId, open }: { a: string; b: string; i: number; byId: Map<string, any>; open: (id: string) => void }) {
  const [res, setRes] = useState<[CheckResult, CheckResult] | null>(null);
  useEffect(() => { Promise.all([loadShowcase(a), loadShowcase(b)]).then((x) => setRes(x as any)).catch(() => {}); }, [a, b]);
  const shared = res ? Object.keys(res[0].gold?.sentences ?? {}).find((d) => d in (res[1].gold?.sentences ?? {})) : undefined;
  const title = res?.[0].hits?.find((h) => h.doc_id === shared)?.title ?? res?.[1].hits?.find((h) => h.doc_id === shared)?.title;
  return (
    <motion.div initial={{ opacity: 0, y: 8 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} transition={{ delay: Math.min(i * 0.03, 0.3) }}
      className="panel p-4 sm:p-5">
      {title && <p className="text-xs ink-3 mb-3">Shared abstract: <span className="italic">{title}</span> <span className="mono">[{shared}]</span></p>}
      <div className="grid md:grid-cols-[1fr_auto_1fr] gap-3 items-stretch">
        <Side id={a} x={byId.get(a)} r={res?.[0]} open={open} />
        <div className="hidden md:flex items-center ink-3"><ArrowLeftRight size={18} /></div>
        <Side id={b} x={byId.get(b)} r={res?.[1]} open={open} />
      </div>
    </motion.div>
  );
}

function Side({ id, x, r, open }: { id: string; x: any; r?: CheckResult; open: (id: string) => void }) {
  if (!x) return null;
  const v = VERDICT[x.verdict as keyof typeof VERDICT];
  return (
    <button onClick={() => open(id)} className="text-left rounded-xl panel-2 p-4 hover:ring-1 hover:ring-[var(--color-accent)] transition">
      <p className="font-medium leading-snug">{x.claim}</p>
      <div className="mt-2 flex flex-wrap items-center gap-2 text-sm">
        <span className="rounded-full px-2.5 py-0.5 text-xs font-bold text-white" style={{ background: v.color }}>{v.short}</span>
        <span className="ink-2">{(x.confidence * 100).toFixed(0)}% confidence</span>
        <span className="ink-3">· expert: {x.gold}</span>
        <span className="ml-auto">{x.correct ? "✓" : "✗"}</span>
      </div>
      {r?.decision?.quotes?.[0] && <p className="mt-2 text-sm ink-2 line-clamp-2">“{r.decision.quotes[0]}”</p>}
    </button>
  );
}
