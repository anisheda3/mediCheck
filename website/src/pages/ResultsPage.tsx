import { useEffect, useState } from "react";
import { motion } from "motion/react";
import { loadResults } from "../lib/api";
import { VERDICT } from "../lib/verdict";

const KIND_COLOR: Record<string, string> = { final: "var(--color-accent)", baseline: "var(--ink-3)", ablation: "var(--color-support)" };

export function ResultsPage() {
  const [d, setD] = useState<any>(null);
  useEffect(() => { loadResults().then(setD); }, []);
  if (!d) return <div className="mx-auto max-w-6xl px-4 py-12"><div className="h-64 panel shimmer" /></div>;
  const h = d.headline;
  return (
    <div className="mx-auto max-w-6xl px-4 py-12 space-y-10">
      <div>
        <p className="text-xs font-semibold uppercase tracking-[0.14em]" style={{ color: "var(--color-accent)" }}>Results</p>
        <h1 className="mt-2 text-3xl sm:text-4xl font-extrabold tracking-tight">300 claims it never saw</h1>
        <p className="mt-3 max-w-3xl ink-2">Everything below is measured on SciFact's 300 expert-labelled dev claims, frozen before any tuning; every setting was chosen by grouped 5-fold cross-validation on the 809 training claims.</p>
      </div>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        {[["Accuracy", `${(h.accuracy * 100).toFixed(1)}%`, `95% CI ${h.accuracy_ci.map((x: number) => (x * 100).toFixed(1)).join("–")}`],
          ["Macro-F1", h.macro_f1.toFixed(3), `CV ${h.cv_macro_f1.toFixed(3)} · CI ${h.macro_f1_ci.join("–")}`],
          ["When confident", `${(h.abstain.accuracy * 100).toFixed(1)}%`, `accuracy on the ${(h.abstain.coverage * 100).toFixed(0)}% it answers`],
          ["vs. 3B judge", `+${h.vs_3b.delta.toFixed(3)}`, `macro-F1 · CI +${h.vs_3b.ci[0]}–${h.vs_3b.ci[1]} · p = ${h.vs_3b.p}`]].map(([k, v, s]) => (
          <motion.div key={k} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="panel p-5">
            <p className="text-sm ink-2">{k}</p><p className="mt-1 text-3xl font-extrabold tracking-tight">{v}</p><p className="mt-1 text-xs ink-3">{s}</p>
          </motion.div>
        ))}
      </div>

      <section className="panel p-5 sm:p-6">
        <h2 className="font-bold text-lg">How we got there</h2>
        <p className="text-sm ink-2">Test macro-F1 of each system, on the same 300 claims.</p>
        <Journey rows={d.journey} />
      </section>

      <section className="panel p-5 sm:p-6 overflow-x-auto">
        <h2 className="font-bold text-lg">Baselines and ablations</h2>
        <p className="text-sm ink-2">The brief's baselines and the final system with one component changed at a time.</p>
        <table className="mt-4 w-full text-sm">
          <thead className="ink-3 text-left"><tr><th className="py-2 pr-3 font-medium">System</th><th className="py-2 px-3 font-medium text-right">Accuracy</th><th className="py-2 px-3 font-medium">Macro-F1</th><th className="py-2 px-3 font-medium text-right">F1 CONTRADICT</th><th className="py-2 pl-3 font-medium text-right">Tokens / claim</th></tr></thead>
          <tbody>
            {d.table.map((r: any) => (
              <tr key={r.system} className={`border-t line ${r.kind === "final" ? "font-semibold" : ""}`}>
                <td className="py-2.5 pr-3"><span className="inline-block h-2 w-2 rounded-full mr-2" style={{ background: KIND_COLOR[r.kind] }} />{r.system}</td>
                <td className="py-2.5 px-3 text-right mono">{r.acc.toFixed(3)}</td>
                <td className="py-2.5 px-3 w-[34%]"><div className="flex items-center gap-2"><div className="h-2 flex-1 rounded-full panel-2 overflow-hidden"><motion.div className="h-full rounded-full" style={{ background: KIND_COLOR[r.kind] }} initial={{ width: 0 }} animate={{ width: `${r.f1 * 100}%` }} transition={{ duration: 0.8 }} /></div><span className="mono w-12 text-right">{r.f1.toFixed(3)}</span></div></td>
                <td className="py-2.5 px-3 text-right mono">{r.f1_c.toFixed(3)}</td>
                <td className="py-2.5 pl-3 text-right mono ink-2">{r.tokens.toLocaleString()}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <div className="grid lg:grid-cols-2 gap-5">
        <section className="panel p-5 sm:p-6">
          <h2 className="font-bold text-lg">Per verdict</h2>
          <p className="text-sm ink-2">Precision / recall / F1 of the final system.</p>
          <div className="mt-4 space-y-4">
            {Object.entries(h.per_class).map(([k, [p, rc, f]]: any) => (
              <div key={k}>
                <div className="flex justify-between text-sm"><span className="font-semibold" style={{ color: (VERDICT as any)[k].color }}>{(VERDICT as any)[k].label}</span><span className="mono ink-2">F1 {f.toFixed(3)}</span></div>
                {[["precision", p], ["recall", rc]].map(([n, v]: any) => (
                  <div key={n} className="mt-1.5 flex items-center gap-2 text-xs"><span className="w-16 ink-3">{n}</span>
                    <div className="h-2 flex-1 rounded-full panel-2 overflow-hidden"><motion.div className="h-full rounded-full" style={{ background: (VERDICT as any)[k].color }} initial={{ width: 0 }} animate={{ width: `${v * 100}%` }} transition={{ duration: 0.8 }} /></div>
                    <span className="mono w-10 text-right">{v.toFixed(2)}</span></div>
                ))}
              </div>
            ))}
          </div>
        </section>
        <section className="panel p-5 sm:p-6">
          <h2 className="font-bold text-lg">Where the 64 failures come from</h2>
          <p className="text-sm ink-2">Each wrong answer traced to the agent that caused it.</p>
          <div className="mt-4 space-y-3">
            {d.errors.map((e: any) => (
              <div key={e.stage}>
                <div className="flex justify-between text-sm"><span>{e.stage}</span><span className="mono">{e.n}</span></div>
                <div className="mt-1 h-2 rounded-full panel-2 overflow-hidden"><motion.div className="h-full rounded-full bg-[var(--color-accent)]" initial={{ width: 0 }} animate={{ width: `${(e.n / 30) * 100}%` }} transition={{ duration: 0.8 }} /></div>
              </div>
            ))}
          </div>
          <div className="mt-6 grid sm:grid-cols-2 gap-3">
            {d.diagnostics.map((x: any) => <div key={x.k} className="rounded-lg panel-2 p-3"><p className="text-xs ink-3">{x.k}</p><p className="text-sm mt-0.5">{x.v}</p></div>)}
          </div>
        </section>
      </div>
    </div>
  );
}

/** Line of test macro-F1 across the five systems: one series, direct labels, recessive grid. */
function Journey({ rows }: { rows: { name: string; model: string; f1: number; note: string }[] }) {
  const W = 980, H = 270, L = 120, R = 120, T = 24, B = 72, lo = 0.5, hi = 0.8;
  const x = (i: number) => L + (i * (W - L - R)) / (rows.length - 1);
  const y = (v: number) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
  const path = rows.map((r, i) => `${i ? "L" : "M"} ${x(i)} ${y(r.f1)}`).join(" ");
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="mt-4 w-full h-auto" role="img" aria-label="test macro-F1 across rounds">
      {[0.5, 0.6, 0.7, 0.8].map((g) => (
        <g key={g}><line x1={L} x2={W - R} y1={y(g)} y2={y(g)} stroke="var(--line)" /><text x={L - 60} y={y(g) + 4} textAnchor="end" fill="var(--ink-3)" style={{ font: "500 11px Inter" }}>{g.toFixed(1)}</text></g>
      ))}
      <motion.path d={path} fill="none" stroke="var(--color-accent)" strokeWidth="2.5" initial={{ pathLength: 0 }} animate={{ pathLength: 1 }} transition={{ duration: 1.1 }} />
      {rows.map((r, i) => (
        <g key={r.name}>
          <circle cx={x(i)} cy={y(r.f1)} r="6" fill="var(--color-accent)" stroke="var(--panel)" strokeWidth="2" />
          <text x={x(i)} y={y(r.f1) - 14} textAnchor="middle" fill="var(--ink)" style={{ font: "700 14px Inter" }}>{r.f1.toFixed(3)}</text>
          <text x={x(i)} y={H - B + 22} textAnchor="middle" fill="var(--ink)" style={{ font: "600 12px Inter" }}>{r.name}</text>
          <foreignObject x={x(i) - 85} y={H - B + 28} width="170" height="40">
            <p style={{ font: "500 10.5px/1.25 Inter", color: "var(--ink-3)", textAlign: "center" }}>{r.model}</p>
          </foreignObject>
        </g>
      ))}
    </svg>
  );
}
