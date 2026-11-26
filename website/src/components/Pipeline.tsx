import { motion } from "motion/react";
import { Check, FileSearch, Gavel, Highlighter, MessageSquareText, Scale } from "lucide-react";
import type { StageState } from "../lib/useChecker";
import type { Stage } from "../lib/types";

const NODES: { id: Stage; title: string; sub: string; Icon: typeof FileSearch }[] = [
  { id: "retrieval", title: "Retriever", sub: "bge-small · top 3 of 5,183", Icon: FileSearch },
  { id: "evidence", title: "Evidence agent", sub: "scores every sentence", Icon: Highlighter },
  { id: "judge", title: "Judge", sub: "Qwen3-4B + LoRA", Icon: Scale },
  { id: "decision", title: "Supervisor", sub: "learned decision rule", Icon: Gavel },
  { id: "explanation", title: "Explainer", sub: "plain English", Icon: MessageSquareText },
];

export function Pipeline({ stages, times }: { stages: Record<Stage, StageState>; times?: Partial<Record<Stage, number>> }) {
  return (
    <div className="panel p-4 sm:p-5">
      <div className="flex items-center justify-between mb-4">
        <p className="text-xs font-semibold uppercase tracking-[0.14em] ink-3">Agent pipeline</p>
        <p className="text-xs ink-3 mono">LangGraph · retrieve → read → judge → decide → explain</p>
      </div>
      <ol className="grid grid-cols-5 gap-2 sm:gap-3 relative">
        {NODES.map((n, i) => {
          const s = stages[n.id];
          const on = s === "active", done = s === "done", skip = s === "skipped";
          return (
            <li key={n.id} className="relative flex flex-col items-center text-center">
              {i < NODES.length - 1 && (
                <div className="absolute top-5 left-[calc(50%+22px)] right-[calc(-50%+22px)] h-px line border-t hidden sm:block">
                  <motion.div className="h-px bg-[var(--color-accent)]" initial={{ width: 0 }}
                    animate={{ width: done ? "100%" : 0 }} transition={{ duration: 0.45 }} />
                </div>
              )}
              <motion.div
                className={`relative z-10 flex h-10 w-10 items-center justify-center rounded-full border transition-colors
                  ${done ? "bg-[var(--color-accent)] border-transparent text-white" : on ? "border-[var(--color-accent)] text-[var(--color-accent)] pulse-ring panel" : "panel ink-3"}
                  ${skip ? "opacity-40" : ""}`}
                animate={{ scale: on ? 1.08 : 1 }} transition={{ type: "spring", stiffness: 300, damping: 18 }}>
                {done ? <Check size={18} strokeWidth={2.6} /> : <n.Icon size={18} />}
              </motion.div>
              <p className={`mt-2 text-[11px] sm:text-sm font-semibold ${skip ? "ink-3" : ""}`}>{n.title}</p>
              <p className="hidden sm:block text-[11px] ink-3 leading-tight">{n.sub}</p>
              <p className="text-[10px] mono ink-3 h-4 mt-0.5">
                {on ? "running…" : done && times?.[n.id] !== undefined ? `${times[n.id]!.toFixed(1)} s` : skip ? "skipped" : ""}
              </p>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
