import { AnimatePresence, motion } from "motion/react";
import { ShieldAlert } from "lucide-react";
import type { Draft } from "../lib/types";

/** The report is Markdown (the same text the Streamlit app shows); the email preview shows it as plain text. */
const plain = (md: string) => md.replace(/\*\*(.+?)\*\*/g, "$1").replace(/(^|\s)_(.+?)_(?=\s|$)/g, "$1$2").replace(/`([^`]+)`/g, "$1").replace(/^> /gm, "  ");

/** Human-in-the-loop: the agent graph is paused before a high-risk tool until a person decides. */
export function ApprovalModal({ draft, onDecide }: { draft: Draft | null; onDecide: (d: "approve" | "reject") => void }) {
  return (
    <AnimatePresence>
      {draft && (
        <motion.div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/55 backdrop-blur-sm"
          initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
          <motion.div className="panel w-full max-w-lg p-6" initial={{ scale: 0.96, y: 10 }} animate={{ scale: 1, y: 0 }}>
            <div className="flex items-center gap-2" style={{ color: "var(--color-unsure)" }}>
              <ShieldAlert size={20} /><h2 className="text-lg font-bold">Approval needed</h2>
            </div>
            <p className="mt-2 text-sm ink-2">The agents are paused before a <b>high-risk tool</b> (<span className="mono">{draft.tool}</span>). Nothing is sent unless you approve.</p>
            <div className="mt-4 rounded-lg panel-2 p-4 text-sm space-y-1">
              <p><span className="ink-3">To:</span> {draft.to}</p>
              <p><span className="ink-3">Subject:</span> {draft.subject}</p>
              <pre className="mt-2 max-h-56 overflow-auto whitespace-pre-wrap text-[13px] ink-2 font-sans">{plain(draft.body)}</pre>
            </div>
            <div className="mt-5 grid grid-cols-2 gap-3">
              <button onClick={() => onDecide("reject")} className="rounded-lg px-4 py-2.5 font-semibold panel-2 border line">Reject</button>
              <button onClick={() => onDecide("approve")} className="rounded-lg px-4 py-2.5 font-semibold text-white bg-[var(--color-accent)]">Approve & send</button>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
