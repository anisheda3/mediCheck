import { useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Cpu, Loader2, PlugZap, X } from "lucide-react";
import { health, setApiBase, type Health } from "../lib/api";
import type { Settings } from "../lib/types";

const LABELS: Record<string, string> = {
  dense: "Dense · bge-small (final)", "dense+rr": "Dense + re-rank", hybrid: "Hybrid · BM25 + dense", "hybrid+rr": "Hybrid + re-rank",
  bm25: "BM25 (keywords)", "bm25+rr": "BM25 + re-rank",
};

export function ConnectDialog({ open, onClose, base, setBase, status, setStatus, settings, setSettings, reportTo, setReportTo }: {
  open: boolean; onClose: () => void; base: string; setBase: (s: string) => void; status: Health | null; setStatus: (h: Health | null) => void;
  settings: Settings; setSettings: (s: Settings) => void; reportTo: string; setReportTo: (s: string) => void;
}) {
  const [url, setUrl] = useState(base);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const connect = async () => {
    setBusy(true); setErr(null);
    const u = url.trim().replace(/\/+$/, "");
    try { const h = await health(u, AbortSignal.timeout(15000)); setStatus(h); setBase(u); setApiBase(u); }
    catch (e: any) {
      setErr(`Could not reach the claim-checker API at ${u || "(empty)"} (${e.message}). Check that it is the link printed by `
        + `Colab_launch_api.ipynb — not the Streamlit app's link from Colab_launch_app.ipynb — and that the Colab cell is still running.`);
      setStatus(null);
    }
    setBusy(false);
  };
  const disconnect = () => { setBase(""); setApiBase(""); setStatus(null); setUrl(""); };
  const set = (k: keyof Settings, v: any) => setSettings({ ...settings, [k]: v });
  return (
    <AnimatePresence>
      {open && (
        <motion.div className="fixed inset-0 z-50 flex items-start justify-center p-4 sm:p-10 bg-black/50 backdrop-blur-sm overflow-y-auto"
          initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={onClose}>
          <motion.div className="panel w-full max-w-xl p-6" initial={{ y: 16, scale: 0.98 }} animate={{ y: 0, scale: 1 }} exit={{ y: 16 }}
            onClick={(e) => e.stopPropagation()}>
            <div className="flex items-center justify-between">
              <h2 className="text-lg font-bold flex items-center gap-2"><PlugZap size={18} /> Live backend</h2>
              <button onClick={onClose} className="ink-3 hover:text-[var(--ink)]"><X size={18} /></button>
            </div>
            <p className="mt-2 text-sm ink-2">
              Without a backend the site replays the 300 pre-computed test claims. To check <b>new</b> claims, run
              <span className="mono"> Claim_Checker_app/Colab_launch_api.ipynb</span> on a free Colab T4 and paste the link it prints.
            </p>
            <div className="mt-4 flex gap-2">
              <input value={url} onChange={(e) => setUrl(e.target.value)} placeholder="https://….trycloudflare.com"
                className="flex-1 rounded-lg px-3 py-2 text-sm panel-2 border line outline-none focus:border-[var(--color-accent)] mono" />
              <button onClick={connect} disabled={busy} className="rounded-lg px-4 py-2 text-sm font-semibold text-white bg-[var(--color-accent)] disabled:opacity-60 inline-flex items-center gap-2">
                {busy && <Loader2 size={15} className="animate-spin" />} Connect
              </button>
            </div>
            {err && <p className="mt-2 text-sm" style={{ color: "var(--color-contradict)" }}>{err}</p>}
            {status && (
              <div className="mt-3 rounded-lg panel-2 p-3 text-sm flex items-start gap-2">
                <Cpu size={16} className="mt-0.5" style={{ color: "var(--color-support)" }} />
                <div>
                  <p><b>Connected.</b> Model: {status.model === "not loaded" ? "loads on the first new claim" : status.model}</p>
                  <p className="ink-3 text-xs mt-0.5">{status.cached.judge.toLocaleString()} cached judge scores · abstain below {(status.threshold * 100).toFixed(0)}%</p>
                  <button onClick={disconnect} className="mt-1 text-xs underline ink-2">Disconnect</button>
                </div>
              </div>
            )}

            <h3 className="mt-6 text-sm font-semibold">Settings <span className="ink-3 font-normal">(live mode · the notebook's ablations)</span></h3>
            <div className="mt-3 grid grid-cols-1 sm:grid-cols-2 gap-3 text-sm">
              <label className="space-y-1"><span className="ink-2">Retriever</span>
                <select value={settings.retriever} onChange={(e) => set("retriever", e.target.value)} className="w-full rounded-lg px-3 py-2 panel-2 border line">
                  {Object.entries(LABELS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                </select></label>
              <label className="space-y-1"><span className="ink-2">Abstracts per claim (k)</span>
                <select value={settings.k} onChange={(e) => set("k", Number(e.target.value))} className="w-full rounded-lg px-3 py-2 panel-2 border line">
                  {[1, 3, 5].map((k) => <option key={k} value={k}>{k}{k === 3 ? " (final)" : ""}</option>)}
                </select></label>
              <label className="space-y-1"><span className="ink-2">Judge reads</span>
                <select value={settings.read} onChange={(e) => set("read", e.target.value)} className="w-full rounded-lg px-3 py-2 panel-2 border line">
                  <option value="full">The whole abstract (final)</option><option value="selected">Only the ≤ 3 evidence sentences</option>
                </select></label>
              <label className="space-y-1"><span className="ink-2">Decision rule</span>
                <select value={settings.rule} onChange={(e) => set("rule", e.target.value)} className="w-full rounded-lg px-3 py-2 panel-2 border line">
                  <option value="learned">Learned aggregator (final)</option><option value="v1">Most confident abstract</option>
                </select></label>
              <label className="flex items-center gap-2"><input type="checkbox" checked={settings.explain} onChange={(e) => set("explain", e.target.checked)} /> Plain-English explanation</label>
              <label className="flex items-center gap-2"><input type="checkbox" checked={settings.abstain} onChange={(e) => set("abstain", e.target.checked)} /> Abstain when unsure</label>
              <label className="space-y-1 sm:col-span-2"><span className="ink-2">Reports are emailed to (after your approval)</span>
                <input value={reportTo} onChange={(e) => setReportTo(e.target.value)} className="w-full rounded-lg px-3 py-2 panel-2 border line" /></label>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
