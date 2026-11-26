import { useMemo, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Search, X } from "lucide-react";
import type { IndexClaim } from "../lib/types";
import { VERDICT } from "../lib/verdict";

/** All 300 frozen test claims, filterable; picking one replays the system's answer. */
export function ClaimBrowser({ open, onClose, claims, onPick }: { open: boolean; onClose: () => void; claims: IndexClaim[]; onPick: (id: string) => void }) {
  const [q, setQ] = useState(""); const [label, setLabel] = useState("all"); const [outcome, setOutcome] = useState("all");
  const rows = useMemo(() => claims.filter((c) =>
    (!q || c.claim.toLowerCase().includes(q.toLowerCase())) && (label === "all" || c.gold === label) &&
    (outcome === "all" || (outcome === "right" ? c.correct : outcome === "wrong" ? !c.correct : c.abstained))), [claims, q, label, outcome]);
  const right = claims.filter((c) => c.correct).length;
  return (
    <AnimatePresence>
      {open && (
        <motion.div className="fixed inset-0 z-50 flex justify-end bg-black/50 backdrop-blur-sm" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={onClose}>
          <motion.aside className="h-full w-full max-w-2xl panel rounded-none sm:rounded-l-2xl flex flex-col" initial={{ x: 60 }} animate={{ x: 0 }} exit={{ x: 60 }} onClick={(e) => e.stopPropagation()}>
            <div className="p-5 border-b line">
              <div className="flex items-center justify-between">
                <h2 className="text-lg font-bold">The 300 frozen test claims</h2>
                <button onClick={onClose} className="ink-3"><X size={18} /></button>
              </div>
              <p className="text-sm ink-2 mt-1">SciFact's expert-labelled dev split, never used for tuning. The system gets <b>{right}</b> right ({(right / claims.length * 100).toFixed(1)}%).</p>
              <div className="mt-3 flex flex-wrap gap-2">
                <div className="flex-1 min-w-[12rem] flex items-center gap-2 rounded-lg px-3 panel-2 border line">
                  <Search size={15} className="ink-3" /><input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Filter claims…" className="w-full bg-transparent py-2 text-sm outline-none" />
                </div>
                <select value={label} onChange={(e) => setLabel(e.target.value)} className="rounded-lg px-2 text-sm panel-2 border line">
                  <option value="all">Any expert label</option><option value="SUPPORT">Supported</option><option value="CONTRADICT">Contradicted</option><option value="NEI">Not enough info</option>
                </select>
                <select value={outcome} onChange={(e) => setOutcome(e.target.value)} className="rounded-lg px-2 text-sm panel-2 border line">
                  <option value="all">Any outcome</option><option value="right">System right</option><option value="wrong">System wrong</option><option value="unsure">System not sure</option>
                </select>
              </div>
            </div>
            <ul className="flex-1 overflow-y-auto divide-y line">
              {rows.map((c) => (
                <li key={c.id}>
                  <button onClick={() => { onPick(c.id); onClose(); }} className="w-full text-left px-5 py-3 hover:bg-[var(--panel-2)] transition">
                    <p className="text-[15px]">{c.claim}</p>
                    <div className="mt-1 flex items-center gap-3 text-xs ink-3">
                      <span>expert: <b style={{ color: (VERDICT as any)[c.gold]?.color }}>{(VERDICT as any)[c.gold]?.short ?? c.gold}</b></span>
                      <span>system: <b style={{ color: VERDICT[c.verdict].color }}>{VERDICT[c.verdict].short}</b> {(c.confidence * 100).toFixed(0)}%</span>
                      {c.abstained && <span style={{ color: "var(--color-unsure)" }}>not sure</span>}
                      <span className="ml-auto">{c.correct ? "✓" : "✗"}</span>
                    </div>
                  </button>
                </li>
              ))}
              {!rows.length && <li className="p-6 text-sm ink-3">No claims match.</li>}
            </ul>
          </motion.aside>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
