import { motion } from "motion/react";
import { Brain, FileSearch, Gavel, Highlighter, MessageSquareText, Scale } from "lucide-react";

const IMG = `${import.meta.env.BASE_URL}img`;
const STEPS = [
  { Icon: FileSearch, t: "Retriever", d: "bge-small embeddings search 5,183 SciFact abstracts and keep the top 3. BM25, hybrid fusion and a cross-encoder re-ranker were compared; dense won on cross-validated Recall@3." },
  { Icon: Highlighter, t: "Evidence agent", d: "Qwen3-4B scores every sentence: “does this give direct evidence for or against the claim?” It keeps at most 3 sentences above a threshold — the quotes you see." },
  { Icon: Scale, t: "Judge", d: "Qwen3-4B with a contrastive LoRA adapter reads each whole abstract and scores the answers SUPPORT / CONTRADICT / NEI from its own token probabilities — no free text to parse." },
  { Icon: Gavel, t: "Supervisor", d: "A logistic-regression aggregator (chosen on CV) turns three abstracts into one calibrated verdict, checks every quote is verbatim, and abstains below 75% confidence." },
  { Icon: MessageSquareText, t: "Explainer", d: "Writes two plain-English sentences from the verdict and the quotes only; any quoted words are checked against the evidence." },
];
const DECISIONS = [
  ["Fine-tune for direction", "Untuned judges were near-blind to “increases” vs “decreases”. Training on each claim plus a negated copy with the label flipped was the single biggest gain (+0.108 macro-F1)."],
  ["Score, don't parse", "Reading the probabilities of the three allowed answers removes parsing failures and gives a real confidence for calibration and abstention."],
  ["Read whole abstracts", "The 4B judge scores 0.777 reading whole abstracts vs 0.764 reading only the three selected sentences; the selected sentences became the quotes."],
  ["Grouped cross-validation", "A single dev split was optimistic (0.636 vs 0.565 on CV). Every setting is chosen on 5 folds grouped by twin claims; the 300 test claims stay frozen."],
  ["Abstain when unsure", "Below the CV-fitted threshold the system says “not sure”: it then answers 65% of claims at 88.7% accuracy."],
  ["Free hardware only", "Everything runs on a free Colab T4: fp16 Qwen3-4B, LoRA r = 8 on the attention projections, ~45 min per adapter."],
];

export function HowPage() {
  return (
    <div className="mx-auto max-w-6xl px-4 py-12 space-y-12">
      <div>
        <p className="text-xs font-semibold uppercase tracking-[0.14em]" style={{ color: "var(--color-accent)" }}>How it works</p>
        <h1 className="mt-2 text-3xl sm:text-4xl font-extrabold tracking-tight">Five agents, one LangGraph</h1>
        <p className="mt-3 max-w-3xl ink-2">A retrieve → read → judge → decide → explain pipeline with a supervisor, run as a LangGraph state graph with memory, human approval before high-risk actions, and tools served over MCP.</p>
      </div>
      <ol className="grid md:grid-cols-5 gap-4">
        {STEPS.map((s, i) => (
          <motion.li key={s.t} initial={{ opacity: 0, y: 10 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} transition={{ delay: i * 0.06 }} className="panel p-4">
            <div className="flex items-center gap-2"><span className="flex h-8 w-8 items-center justify-center rounded-lg text-white bg-[var(--color-accent)]"><s.Icon size={16} /></span><span className="mono text-xs ink-3">0{i + 1}</span></div>
            <h3 className="mt-3 font-semibold">{s.t}</h3><p className="mt-1 text-sm ink-2 leading-relaxed">{s.d}</p>
          </motion.li>
        ))}
      </ol>
      <figure className="panel p-3"><img src={`${IMG}/01_system_architecture.png`} alt="System architecture" className="w-full rounded-lg bg-white" /></figure>
      <section>
        <h2 className="text-2xl font-bold flex items-center gap-2"><Brain size={20} /> Key decisions</h2>
        <div className="mt-4 grid md:grid-cols-2 lg:grid-cols-3 gap-4">
          {DECISIONS.map(([t, d]) => <div key={t} className="panel p-5"><h3 className="font-semibold">{t}</h3><p className="mt-1.5 text-sm ink-2 leading-relaxed">{d}</p></div>)}
        </div>
      </section>
      <div className="grid lg:grid-cols-2 gap-4">
        <figure className="panel p-3"><img src={`${IMG}/03_training_and_evaluation.png`} alt="Training and evaluation protocol" className="w-full rounded-lg bg-white" /></figure>
        <figure className="panel p-3"><img src={`${IMG}/02_retrieval_stack.png`} alt="Retrieval stack" className="w-full rounded-lg bg-white" /></figure>
      </div>
      <section className="panel p-6">
        <h2 className="text-xl font-bold">Limits</h2>
        <ul className="mt-3 space-y-2 text-sm ink-2 list-disc pl-5">
          <li>It knows only 5,183 curated abstracts: “not enough info” means “not in this library”, not “false”.</li>
          <li>Abstracts only — no full papers, study quality or publication dates. It is a research demo, not medical advice.</li>
          <li>Some confident “errors” look like gaps in SciFact's own labels (a blind label audit is part of the project).</li>
        </ul>
      </section>
    </div>
  );
}
