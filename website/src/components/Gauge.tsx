import { motion } from "motion/react";

/** Semicircle confidence gauge with a tick at the abstain threshold. */
export function Gauge({ value, threshold, color }: { value: number; threshold: number; color: string }) {
  const r = 52, cx = 64, cy = 64, len = Math.PI * r;
  const a = Math.PI * (1 - threshold);
  const pt = (rad: number) => [cx + rad * Math.cos(a), cy - rad * Math.sin(a)];
  const [x1, y1] = pt(r + 8), [x2, y2] = pt(r - 8);
  const arc = `M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`;
  return (
    <svg viewBox="-6 -8 140 86" className="w-36 shrink-0" role="img" aria-label={`confidence ${Math.round(value * 100)}%`}>
      <path d={arc} fill="none" stroke="var(--line)" strokeWidth="10" strokeLinecap="round" />
      <motion.path d={arc} fill="none" stroke={color} strokeWidth="10" strokeLinecap="round" strokeDasharray={len}
        initial={{ strokeDashoffset: len }} animate={{ strokeDashoffset: len * (1 - value) }} transition={{ duration: 0.9, ease: "easeOut" }} />
      <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="var(--ink-2)" strokeWidth="2" strokeLinecap="round" />
      <text x={cx} y={cy - 8} textAnchor="middle" fill="var(--ink)" style={{ font: "700 22px Inter" }}>{Math.round(value * 100)}%</text>
      <text x={cx} y={cy + 9} textAnchor="middle" fill="var(--ink-3)" style={{ font: "500 9px Inter" }}>confidence</text>
      <text x={x1} y={y1 - 3} textAnchor={threshold > 0.5 ? "start" : "end"} fill="var(--ink-3)" style={{ font: "600 8px Inter" }}>{Math.round(threshold * 100)}%</text>
    </svg>
  );
}
