"""What each agent does — the functions of P08_Colab_Qwen3_4B_v2.ipynb (§5b), unchanged, so the app gives the notebook's answers.

    Evidence agent : P("Yes") for every sentence of a retrieved abstract; keeps <= 3 sentences above tau (the quotes)
    Judge agent    : log P(SUPPORT / CONTRADICT / NEI) for each abstract; the final system reads the WHOLE abstract
    Supervisor     : combines the abstracts into one verdict with the learned decision rule chosen on CV (logistic
                     regression on the per-abstract probabilities), checks the quotes are verbatim, abstains below the
                     CV threshold
    Explainer      : two plain-English sentences from the verdict and the quotes only
"""
import json
import re
from functools import lru_cache

import numpy as np

from . import config, data, model

LABELS = config.LABELS

# ---------------------------------------------------------------- prompts (copied from the notebook)
EVID_SYSTEM = "You help fact-check scientific claims by judging single sentences from research abstracts."
JUDGE_SYSTEM = ("You are a careful scientific fact-checker. Decide whether the evidence supports the claim, "
                "contradicts it, or does not give enough information. Use only the evidence shown.")
JUDGE_Q = ("Does the evidence SUPPORT the claim, CONTRADICT it, or is there not enough information (NEI)?\n"
           "Answer with exactly one word: SUPPORT, CONTRADICT or NEI.")
EXPLAIN_SYSTEM = "You explain scientific fact-checks to the general public in plain English."


def evid_prompt(claim, title, sent):
    return model.chat(EVID_SYSTEM, f'Claim: {claim}\n\nSentence from the abstract "{title}":\n"{sent}"\n\n'
                      "Does this sentence give direct evidence that supports or contradicts the claim? Answer Yes or No.")


def fmt_sents(sents): return "\n".join(f"[{i + 1}] {s}" for i, s in enumerate(sents))
def judge_user(claim, title, sents): return f'Claim: {claim}\n\nEvidence from the abstract "{title}":\n{fmt_sents(sents)}\n\n{JUDGE_Q}'
def judge_prompt(claim, title, sents): return model.chat(JUDGE_SYSTEM, judge_user(claim, title, sents))


def softmax(x):
    x = np.asarray(x, dtype=float); e = np.exp(x - x.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)


# ---------------------------------------------------------------- evidence agent
def sentence_scores(claim: str, doc_ids: list) -> dict:
    """doc_id -> P(evidence) per sentence; one batched pass over every sentence not cached yet."""
    docs = data.docs(); prompts, spans = [], {}
    for d in doc_ids:
        s = docs[d]["sents"]; spans[d] = (len(prompts), len(prompts) + len(s))
        prompts += [evid_prompt(claim, docs[d]["title"], x) for x in s]
    lps = model.evidence_scorer().score_next_token(prompts, ["Yes", "No"])
    return {d: [float(softmax(lp)[0]) for lp in lps[a:b]] for d, (a, b) in spans.items()}


def select(scores: list, tau: float = config.TAU, max_n: int = config.MAX_EVIDENCE_SENTS) -> list:
    order = [int(i) for i in np.argsort(-np.asarray(scores), kind="stable")]
    return sorted([i for i in order if scores[i] >= tau][:max_n] or order[:1])


# ---------------------------------------------------------------- judge agent
def judge_lp(claim: str, doc_id: str, idx=None) -> list:
    """idx=None: the judge reads the whole abstract (final system); otherwise only those sentences (ablation A1)."""
    d = data.docs()[doc_id]; sents = d["sents"] if idx is None else [d["sents"][i] for i in idx]
    return model.judge_scorer().score(judge_prompt(claim, d["title"], sents), LABELS)


# ---------------------------------------------------------------- supervisor: decision rules
@lru_cache(maxsize=1)
def rule() -> dict:
    return json.load(open(config.DATA_DIR / "decision_rule.json", encoding="utf-8"))


def agg_features(doc_lps) -> np.ndarray:
    """The notebook's 12 claim-level features: rank-1 abstract's (S, C, N); the most confident non-NEI abstract's (S, C, N);
    max S, max C, min N, mean N; the shares of abstracts whose arg-max is S and C."""
    P = np.array([softmax(lp) for _, lp in doc_lps if lp is not None] or [[0.0, 0.0, 1.0]]); am = P.argmax(1); nn = am != 2
    top = P[nn][int(np.argmax(P[nn][:, :2].max(1)))] if nn.any() else np.array([0.0, 0.0, 1.0])
    return np.concatenate([P[0], top, [P[:, 0].max(), P[:, 1].max(), P[:, 2].min(), P[:, 2].mean(), (am == 0).mean(), (am == 1).mean()]])


def learned_rule(doc_lps, T: float = 1.0):
    """The final system's decision layer: logistic regression (fitted on the CV claims) on the per-abstract probabilities.
    Returns (verdict, confidence, deciding abstract, per-abstract probabilities)."""
    r = rule(); per = [(d, softmax(lp)) for d, lp in doc_lps if lp is not None]
    z = ((agg_features(doc_lps) - np.array(r["scaler_mean"])) / np.array(r["scaler_scale"])) @ np.array(r["coef"]).T + np.array(r["intercept"])
    p = softmax(z / T); v = int(np.argmax(p))
    d = max(per, key=lambda t: t[1][v])[0] if (v != 2 and per) else None
    return LABELS[v], float(p[v]), d, per


def v1_rule(doc_lps, T: float = 1.0):
    """The first 4B run's rule: the most confident non-NEI abstract decides (class offsets fitted on CV)."""
    off = rule()["v1_rule_offsets"]
    per = [(d, softmax((np.asarray(lp, float) + [off[0], off[1], 0.0]) / T)) for d, lp in doc_lps if lp is not None]
    if not per: return "NEI", 1.0, None, per
    cand = [(float(max(p[0], p[1])), d, p) for d, p in per if int(np.argmax(p)) != 2]
    if cand:
        conf, d, p = max(cand, key=lambda t: t[0]); return LABELS[int(np.argmax(p))], conf, d, per
    return "NEI", float(min(p[2] for _, p in per)), None, per


def decide(doc_lps, which: str = "learned", calibrated: bool = True):
    T = rule()["temperature"] if calibrated else 1.0
    return (learned_rule if which == "learned" else v1_rule)(doc_lps, T)


def quotes_for(doc_id, selected) -> tuple:
    """The deciding abstract's selected sentences, and whether each is a verbatim substring of the raw corpus text."""
    if doc_id is None or not selected: return [], True
    d = data.docs()[doc_id]; quotes = [d["sents"][i] for i in selected]
    return quotes, all(data.norm(q) in data.norm(d["text"]) for q in quotes)


# ---------------------------------------------------------------- explainer
def explain(claim: str, verdict: str, quotes: list) -> tuple:
    ev = "\n".join(f'- "{q}"' for q in quotes) or "- (no evidence sentence was found)"
    user = (f"Claim: {claim}\nVerdict: {verdict}\nEvidence quoted from research abstracts:\n{ev}\n\n"
            "In at most two short sentences, explain the verdict to a non-expert. Use only the evidence above; "
            "if you quote, copy the words exactly inside double quotes.")
    text = model.generate(model.chat(EXPLAIN_SYSTEM, user))
    quoted = re.findall(r'"([^"]{8,})"', text)
    return text, all(any(data.norm(q) in data.norm(s) for s in quotes) for q in quoted)
