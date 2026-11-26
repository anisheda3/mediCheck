import { useEffect, useState } from "react";
import { motion } from "motion/react";
import { ChevronDown, Crown } from "lucide-react";
import type { Evidence, Hit } from "../lib/types";
import { VERDICT, tint } from "../lib/verdict";

const BARS: { key: 0 | 1 | 2; label: string; color: string }[] = [
  { key: 0, label: "Supports", color: VERDICT.SUPPORT.color },
  { key: 1, label: "Contradicts", color: VERDICT.CONTRADICT.color },
  { key: 2, label: "Not enough info", color: VERDICT.NEI.color },
];

/** One retrieved abstract: retrieval score, the judge's three probabilities, and every sentence tinted by its evidence score. */
export function AbstractCard({ hit, rank, evidence, probs, decisive, goldSents, isGoldDoc, readMode }: {
  hit: Hit; rank: number; evidence?: Evidence; probs?: [number, number, number]; decisive: boolean;
  goldSents?: number[]; isGoldDoc: boolean; readMode?: string;
}) {
  const [open, setOpen] = useState(false);
  useEffect(() => { if (decisive) setOpen(true); }, [decisive]);
  const sents = hit.sentences; const sel = new Set(evidence?.selected ?? []);
  // collapsed: the first two sentences for context, plus every quoted or expert-cited sentence
  const keep = (i: number) => i < 2 || sel.has(i) || !!goldSents?.includes(i);
  const shown = sents.map((s, i) => [s, i] as const).filter(([, i]) => open || keep(i));
  return (
    <motion.article layout initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: rank * 0.07 }}
      className={`panel p-4 sm:p-5 ${decisive ? "glow" : ""}`}>
      <header className="flex items-start gap-3">
        <span className="mono text-xs ink-3 mt-1">#{rank + 1}</span>
        <div className="flex-1 min-w-0">
          <h3 className="font-semibold leading-snug">{hit.title}</h3>
          <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs ink-3">
            <span className="mono">[{hit.doc_id}]</span>
            <span>retrieval score <span className="mono ink-2">{hit.score.toFixed(3)}</span></span>
            {isGoldDoc && <span className="rounded-full px-2 py-0.5 panel-2 ink-2">expert-cited for this claim</span>}
            {decisive && <span className="inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-white" style={{ background: "var(--color-accent)" }}><Crown size={11} /> deciding abstract</span>}
          </div>
        </div>
      </header>

      {probs ? (
        <div className="mt-4">
          <div className="flex h-2.5 w-full overflow-hidden rounded-full gap-0.5">
            {BARS.map((b) => (
              <motion.div key={b.key} className="h-full first:rounded-l-full last:rounded-r-full" style={{ background: b.color }}
                initial={{ width: 0 }} animate={{ width: `${Math.max(probs[b.key] * 100, 0.6)}%` }} transition={{ duration: 0.7 }} />
            ))}
          </div>
          <div className="mt-1.5 flex flex-wrap gap-x-4 text-xs ink-2">
            {BARS.map((b) => (
              <span key={b.key} className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full" style={{ background: b.color }} />{b.label} <b className="mono">{(probs[b.key] * 100).toFixed(1)}%</b>
              </span>
            ))}
            <span className="ink-3 ml-auto">judge read {readMode === "selected" ? "the selected sentences" : "the whole abstract"}</span>
          </div>
        </div>
      ) : evidence ? <div className="mt-4 h-2.5 rounded-full shimmer" /> : null}

      <ol className="mt-4 space-y-1">
        {shown.map(([s, i], j) => {
          const score = evidence?.scores?.[i];
          const picked = sel.has(i); const gold = goldSents?.includes(i);
          return (
            <li key={i} className={`relative rounded-md ${!open && j > 0 && shown[j - 1][1] !== i - 1 ? "mt-3" : ""} px-2.5 py-1.5 text-[14px] leading-relaxed transition-colors`}
              style={{ background: score !== undefined ? tint("var(--color-accent)", Math.min(score, 1) * 0.32) : undefined,
                       outline: picked ? "1.5px solid var(--color-accent)" : undefined }}>
              <span className="mono text-[11px] ink-3 mr-2">{i}</span>{s}
              <span className="ml-2 inline-flex gap-1 align-middle">
                {picked && <span className="rounded px-1.5 text-[10px] font-semibold text-white" style={{ background: "var(--color-accent)" }}>QUOTED</span>}
                {gold && <span className="rounded px-1.5 text-[10px] font-semibold border line ink-2">GOLD</span>}
                {score !== undefined && score >= 0.05 && <span className="mono text-[10px] ink-3">{score.toFixed(2)}</span>}
              </span>
            </li>
          );
        })}
      </ol>
      {shown.length < sents.length || open ? (
        <button onClick={() => setOpen(!open)} className="mt-2 inline-flex items-center gap-1 text-sm ink-2 hover:text-[var(--color-accent)]">
          <ChevronDown size={15} className={open ? "rotate-180 transition" : "transition"} />{open ? "Show less" : `Show all ${sents.length} sentences`}
        </button>
      ) : null}
    </motion.article>
  );
}
