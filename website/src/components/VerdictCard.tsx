import { motion } from "motion/react";
import { BadgeCheck, CircleAlert, Mail, Quote, Sparkles } from "lucide-react";
import type { CheckResult } from "../lib/types";
import { VERDICT, tint } from "../lib/verdict";
import { Gauge } from "./Gauge";

export function VerdictCard({ r, live, onEmail, emailStatus }: { r: CheckResult; live: boolean; onEmail?: () => void; emailStatus?: string | null }) {
  const d = r.decision;
  if (!d) {
    return (
      <div className="panel p-6 space-y-4">
        <div className="h-5 w-32 rounded shimmer" /><div className="h-16 w-2/3 rounded shimmer" /><div className="h-24 rounded shimmer" />
      </div>
    );
  }
  const v = d.abstained ? VERDICT.UNSURE : VERDICT[d.verdict];
  const gold = r.gold?.label;
  const decisive = r.hits?.find((h) => h.doc_id === d.decisive_doc);
  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="panel overflow-hidden"
      style={{ borderColor: tint(v.color, 0.55) }}>
      <div className="h-1.5" style={{ background: v.color }} />
      <div className="p-5 sm:p-6">
        <p className="text-xs font-semibold uppercase tracking-[0.14em] ink-3">Verdict</p>
        <div className="mt-2 flex items-start justify-between gap-4">
          <div>
            <h2 className="text-3xl sm:text-4xl font-extrabold tracking-tight" style={{ color: v.color }}>{v.label}</h2>
            <p className="mt-1 ink-2">{v.blurb}</p>
            {d.abstained && <p className="mt-1 text-sm ink-3">Best guess: <span className="font-semibold">{VERDICT[d.verdict].label}</span></p>}
          </div>
          <Gauge value={d.confidence} threshold={d.threshold} color={v.color} />
        </div>

        {gold && gold !== "MIXED" && (
          <div className="mt-4 inline-flex items-center gap-2 rounded-full px-3 py-1 text-sm panel-2">
            {gold === d.verdict ? <BadgeCheck size={16} style={{ color: "var(--color-support)" }} /> : <CircleAlert size={16} style={{ color: "var(--color-unsure)" }} />}
            <span>SciFact's expert label: <b>{VERDICT[gold].label}</b>{gold === d.verdict ? " — matches" : " — differs"}</span>
          </div>
        )}

        {d.quotes.length > 0 && (
          <div className="mt-5">
            <p className="text-xs font-semibold uppercase tracking-[0.14em] ink-3 flex items-center gap-1.5"><Quote size={13} /> Evidence, quoted verbatim</p>
            {decisive && <p className="mt-1 text-sm ink-2">from <span className="italic">{decisive.title}</span> <span className="mono ink-3">[{decisive.doc_id}]</span></p>}
            <div className="mt-2 space-y-2">
              {d.quotes.map((q, i) => (
                <blockquote key={i} className="rounded-lg px-4 py-3 text-[15px] leading-relaxed panel-2 border-l-4" style={{ borderColor: v.color }}>“{q}”</blockquote>
              ))}
            </div>
          </div>
        )}

        {r.explanation ? (
          <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="mt-5">
            <p className="text-xs font-semibold uppercase tracking-[0.14em] ink-3 flex items-center gap-1.5"><Sparkles size={13} /> In plain English</p>
            <p className="mt-2 text-[15px] leading-relaxed">{r.explanation.text}</p>
            {!r.explanation.verbatim && <p className="mt-1 text-xs" style={{ color: "var(--color-unsure)" }}>Warning: a quote in the explanation is not verbatim.</p>}
          </motion.div>
        ) : r.source === "showcase" && (
          <p className="mt-5 text-sm ink-3">The plain-English explanation is written live by the model; connect the Colab backend to see it for this claim.</p>
        )}

        <div className="mt-6 flex flex-wrap items-center gap-3">
          {live && onEmail && (
            <button onClick={onEmail} className="inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-sm font-medium panel-2 border line hover:border-[var(--color-accent)] transition">
              <Mail size={15} /> Email this report
            </button>
          )}
          {emailStatus && <span className="text-sm ink-2">{emailStatus === "sent" ? "📧 Sent after human approval (see outbox)." : "🚫 Rejected — nothing was sent."}</span>}
          <span className="text-xs ink-3 mono ml-auto">{r.source === "showcase" ? "replay of the Colab run · 300-claim test set" : "live · Colab backend"}</span>
        </div>
      </div>
    </motion.div>
  );
}
