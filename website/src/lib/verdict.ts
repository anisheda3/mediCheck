import type { Verdict } from "./types";

export const VERDICT: Record<Verdict | "UNSURE", { label: string; short: string; color: string; blurb: string }> = {
  SUPPORT: { label: "Supported", short: "SUPPORT", color: "var(--color-support)", blurb: "The research backs this claim." },
  CONTRADICT: { label: "Contradicted", short: "CONTRADICT", color: "var(--color-contradict)", blurb: "The research says the opposite." },
  NEI: { label: "Not enough info", short: "NEI", color: "var(--color-nei)", blurb: "Nothing in the library settles it." },
  UNSURE: { label: "Not sure", short: "NOT SURE", color: "var(--color-unsure)", blurb: "Confidence is below the threshold, so the system abstains." },
};

export const pct = (x: number, d = 0) => `${(x * 100).toFixed(d)}%`;
export const tint = (color: string, amount: number) => `color-mix(in oklab, ${color} ${Math.round(amount * 100)}%, transparent)`;
