<div align="center">

# 🩺 MediCheck · Scientific Claim Checker

**Type a health or science claim. Get a verdict backed by research papers, with the evidence quoted word for word.**

[![Live demo](https://img.shields.io/badge/demo-live%20website-2ea44f?style=for-the-badge&logo=githubpages&logoColor=white)](https://anisheda3.github.io/mediCheck/)
[![Macro-F1](https://img.shields.io/badge/test%20macro--F1-0.777-blue?style=for-the-badge)](#5-evaluation-frozen-300-claim-test-set)
[![Accuracy](https://img.shields.io/badge/accuracy-78.7%25-blue?style=for-the-badge)](#5-evaluation-frozen-300-claim-test-set)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Qwen3--4B%20%2B%20LoRA-FFD21E?logo=huggingface&logoColor=black)
![LangGraph](https://img.shields.io/badge/LangGraph-multi--agent-1C3C3C?logo=langchain&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![React](https://img.shields.io/badge/React-Vite%20%2B%20Tailwind-61DAFB?logo=react&logoColor=black)
![Colab](https://img.shields.io/badge/Runs%20on-free%20Colab%20T4-F9AB00?logo=googlecolab&logoColor=white)

[**Live demo**](https://anisheda3.github.io/mediCheck/) ·
[**Setup**](#-setup) ·
[**How it works**](#2-the-pipeline-what-happens-to-one-claim) ·
[**Results**](#5-evaluation-frozen-300-claim-test-set) ·
[**Repository map**](#repository-map)

</div>

**Team:** G. Abhinav Reddy (S20230030379) · Bhargav M (S20230030371) · Anish Eda (S20230030377)
**Course:** Generative AI Systems (UG3/UG4), group project P08, *"Scientific Claim Checker: Retrieve, Read and Judge"*

> **In one line:** you type a health or science claim, and the system finds research papers about it, picks out the
> sentences that matter, decides whether the research **supports** the claim, **contradicts** it, or **doesn't say**,
> quotes the evidence word for word and explains the verdict in plain English.

| Final result, 300 test claims never used for tuning | |
|---|---|
| **Accuracy** | **78.7 %** (0.787, 95% CI 0.740–0.833) |
| **Macro-F1** (the main metric: the average over the three verdicts) | **0.777** (0.729–0.825) |
| Where we started (first system) | 0.548 macro-F1 |
| Hardware | One free Google Colab T4 GPU; the app also runs on an 8 GB laptop GPU |

---

# 🚀 Setup

There are three ways to use the project, from no install at all to the full model on your own GPU.

| Option | What you get | Needs |
|---|---|---|
| **A. Website (showcase)** | All 300 test claims replayed stage by stage | A browser: [anisheda3.github.io/mediCheck](https://anisheda3.github.io/mediCheck/) |
| **B. Streamlit app** | The full multi-agent app on your machine (new claims, memory, MCP, human approval) | Python 3.10+, ~10 GB disk, a GPU recommended |
| **C. Final notebook** | Re-run the training and evaluation | A Google Colab T4 |

### Prerequisites
- **Git** and **Python 3.10+** (`python --version`)
- **Node.js 20+** (only to develop the website; `node --version`)
- **The model artefacts.** The fine-tuned LoRA adapters (`*.safetensors`), embeddings (`*.npy`) and score caches
  (`cache_*.jsonl`) are too large for Git and are not in this repository. Put the project's `P08_4B` folder
  (from our Google Drive) at the repository root, so that `P08_4B/artefacts/lora_4b_full/all_cv/` exists.

### 1. Clone
```bash
git clone https://github.com/anisheda3/mediCheck.git
cd mediCheck
```

### 2. Option B: run the Streamlit app
```bash
cd Claim_Checker_app
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell
# source .venv/bin/activate         # macOS / Linux
pip install -r requirements.txt     # install a CUDA build of torch first if you have an NVIDIA GPU (pytorch.org)
python check_setup.py --warm        # once: checks the setup, downloads Qwen3-4B (~8 GB), pre-computes the examples
streamlit run app.py                # opens http://localhost:8501
```
The app looks for the artefacts in `../P08_4B/artefacts`; set the `CLAIM_ARTEFACTS` environment variable to use another
folder. No API key is needed. A new claim takes about 8 s for the verdict on an 8 GB laptop GPU. No local GPU? Open
`Claim_Checker_app/Colab_launch_app.ipynb` in Colab instead. Full details: [`Claim_Checker_app/README.md`](Claim_Checker_app/README.md).

### 3. Website: develop locally
```bash
cd website
npm install
npm run dev                         # http://localhost:5173
npm run build                       # static site in website/dist/
```
**Live mode:** run `Claim_Checker_app/Colab_launch_api.ipynb` on a Colab T4. It prints a link that opens the website
already connected to the backend. Full details: [`website/README.md`](website/README.md).

**Deploying:** every push to `main` that changes `website/` rebuilds the site with GitHub Actions
(`.github/workflows/deploy-website.yml`). One-time setting: **Settings → Pages → Source: GitHub Actions**.

### 4. Option C: re-run the final notebook
See [Running the final notebook](#running-the-final-notebook-colab-t4) below.

---

# Part 1 — The project in plain words

## The problem
Health and science misinformation spreads faster than experts can check it. *"Vitamin D prevents fractures"*, *"this drug
increases bleeding"*: claims like these are repeated everywhere, and checking one properly means finding the right
studies, reading them, and judging what they actually say. That's slow, skilled work.

We built a system that does a first pass of that work automatically, and **shows its reasoning** so a person can verify it.

## What it does, step by step
Think of four specialists working together, plus a manager:

| | Who | What they do | Everyday analogy |
|---|---|---|---|
| 1 | **Retriever** | Searches 5,183 research abstracts and picks the 3 most relevant to the claim | A librarian fetching the right papers |
| 2 | **Evidence agent** | Reads every sentence of those papers and marks the ones that bear on the claim | Someone with a highlighter |
| 3 | **Judge** | Reads each paper and decides: supports, contradicts, or not enough information | The expert reviewer |
| 4 | **Supervisor** | Combines the three papers' verdicts into one answer, checks the quotes are real, and says "not sure" when confidence is low | The editor who signs off |
| 5 | **Explainer** | Writes two plain-English sentences for a non-expert | The science journalist |

**Example.** Claim: *"Dexamethasone decreases risk of postoperative bleeding."*
→ The system finds a study of children having their tonsils removed and answers **CONTRADICT** (confidence 0.95),
quoting: *"…dexamethasone … was associated with an increased risk of postoperative bleeding."* The research says the
opposite of the claim.

## How well does it work?
On 300 claims it had never seen, it agrees with the expert-annotated answers **79% of the time**. A simple
guess-the-most-common-answer baseline scores 41%, and an off-the-shelf reasoning model (DeBERTa NLI) scores 51%. When the
system is confident (the top 65% of claims), it is right **89%** of the time, and for the rest it says *"not sure"*
instead of guessing.

## The most important things we learned
1. **The "judge" is the hard part, not the search.** Finding the right paper was already good. Deciding whether a paper
   *supports* or *contradicts* a claim was the bottleneck, especially when a claim is a near-copy of a true claim with
   the direction flipped ("increases" ↔ "decreases").
2. **Teaching the model with flipped examples fixed that.** We fine-tuned the judge on pairs like *"X reduces Y"*
   (true) and *"X does not reduce Y"* (false) built from the same paper. This one idea gave the biggest jump of the whole
   project (+0.11).
3. **Let the judge read the whole paper.** Our bigger 4B model did much better reading complete abstracts than only
   the three "highlighted" sentences. The highlighter is still useful, for showing the user the evidence.
4. **Honest limits.** It only knows these 5,183 abstracts. "Not enough information" means "not in this library", not
   "not true". Some of its "mistakes" look like gaps in the dataset's own labels.

---

# Part 2 — The technical story

The sections below follow the path a claim takes through the system, then the way the system was built and chosen.

## 1. Data

| Source (Hugging Face, loaded with `load_dataset` in the notebook) | Used for |
|---|---|
| `mteb/scifact` · corpus | **The knowledge base**: 5,183 abstracts. The retrieval index is built only from this |
| `allenai/scifact_entailment` · train / validation | Gold (claim, abstract) pairs: verdict + evidence sentence indices |
| `allenai/scifact` (the authors' release) | The original sentence splits and evidence sets, for exact sentence-level evaluation |
| `tdiggelm/climate_fever` | Out-of-domain test (stretch goal) |

**Splits.**
- **Test set:** SciFact's labelled *validation* split, **300 claims**, frozen (SHA-1 `b912d9de5c5a`). Its test labels
  were never released.
- **Tuning:** all 809 labelled *train* claims form a **grouped 5-fold cross-validation (CV) pool**. Folds are
  stratified by label and **grouped by twin cluster**. SciFact contains near-identical "twin" claims with opposite
  labels, and a claim must never sit in a different fold from its twin.
- **Rule:** every tuned value (retriever, k, thresholds, LoRA, decision rule, temperature) is chosen on CV.
- **Label balance (test):** 124 SUPPORT / 64 CONTRADICT / 112 NEI.

## 2. The pipeline: what happens to one claim

![System architecture](diagrams/01_system_architecture.png)

```
claim ─► Retriever ── top-3 abstracts (bge-small dense search over 5,183 abstracts)
      ─► Evidence agent ── P("Yes") for every sentence (Qwen3-4B), keeps ≤ 3 above τ → the quotes
      ─► Judge ── log P(SUPPORT | CONTRADICT | NEI) per abstract (Qwen3-4B + contrastive LoRA), reads the WHOLE abstract
      ─► Supervisor ── learned aggregator → one verdict + calibrated confidence; checks quotes are verbatim; abstains if unsure
      ─► Explainer ── 2 plain-English sentences from the verdict and the quotes only
```
The agents are nodes of a **LangGraph `StateGraph`** (Module 4 lab). The graph's verdicts are asserted to equal the plain
function path.

### 2.1 Retriever (Module 3 RAG lab)
![Retrieval stack](diagrams/02_retrieval_stack.png)
- **What we compared:** BM25 (keywords), dense (`BAAI/bge-small-en-v1.5` + FAISS inner product), and hybrid
  (Reciprocal Rank Fusion of the two), each with and without a cross-encoder re-ranker (`ms-marco-MiniLM-L-6-v2` on the
  top 20).
- **Chosen: dense, k = 3**, by a rule fixed in advance: best CV Recall@3. Dense scored 0.935 on CV (test 0.859).
- **The re-ranker is kept as an ablation.** It raises test Recall@3 to 0.898 but leaves final accuracy unchanged.
- **Sanity check:** our BM25 and bge-small reproduce the published BEIR SciFact nDCG@10 (0.664 vs 0.665; 0.706 vs 0.713).

### 2.2 Evidence agent
- **Method:** the LLM is asked, for each sentence, *"Does this sentence give direct evidence that supports or
  contradicts the claim? Answer Yes or No."* We read **P("Yes")** from the model's own token probabilities; no text is
  parsed.
- **Selection:** the agent keeps at most 3 sentences above a threshold τ fitted on CV gold rationales.
- **Result:** best sentence F1 (0.573) of the three methods compared (LLM, cross-encoder, "last two sentences").

### 2.3 Judge: scoring, not generating
- **Structured output:** the judge never writes free text. We score the three allowed answers (`SUPPORT`,
  `CONTRADICT`, `NEI`) and read their **log-probabilities**: no parsing errors, and a real confidence for calibration
  and abstention. This plays the role of `outlines` from the Structured_Generation_Lab.
- **Final judge:** `Qwen/Qwen3-4B-Instruct-2507` in fp16 with a **contrastive LoRA adapter** (§3). It reads each
  retrieved abstract in full.

### 2.4 Supervisor and decision rule
Three candidate rules were compared on CV:
1. the most confident non-NEI abstract decides, with class offsets on a 0.5 grid;
2. the same rule with the offsets refined on a 0.125 grid;
3. a **logistic-regression aggregator** over 12 features of the per-abstract probabilities.

CV chose the logistic regression (0.773 vs 0.763 vs 0.761). The supervisor also applies a CV-fitted temperature
(T* = 1.1). It **abstains** below a CV-fitted confidence threshold (0.751), and it checks that every quoted sentence is a
verbatim substring of the corpus (100% of claims).

### 2.5 Explainer
Writes ≤ 2 sentences for a non-expert from the verdict and the quotes only. Any words it puts in quotation marks are
checked against the evidence, and a warning is shown if they aren't verbatim.

## 3. Fine-tuning: the contrastive LoRA judge (Module 6 Fine_Tuning_Lab)
![Training and evaluation protocol](diagrams/03_training_and_evaluation.png)
- **Recipe:** LoRA r = 8, α = 16, dropout 0.05 on the attention q/v projections; lr 3e-4; 2 epochs; batch 2 × gradient
  accumulation 4. Loss only on the label tokens, with class weights.
- **Training data:** every gold (claim, abstract) pair from the CV pool, with the **whole abstract** in the prompt,
  **plus one negated copy of every SUPPORT/CONTRADICT pair with its label flipped**. Example: *"X increases Y"* →
  *"X does not increase Y"*. These contrast pairs teach the model to check the direction of a claim.
- **Honest CV:** one adapter per fold, each judging only the claims it never saw. One adapter trained on all CV claims
  judges the test set.
- **Hardware:** a T4 has no bfloat16, so the base runs in fp16, the LoRA weights in fp32, with gradient scaling. About
  45 min per adapter.

## 4. How we got here: the journey and the decisions
![How the architecture evolved](diagrams/04_architecture_evolution.png)

| Round | What we built | Test macro-F1 | What we learned / decided |
|---|---|---|---|
| **1** | Qwen2.5-1.5B zero-shot judge, hybrid retriever, k = 1, tuned on one 25% dev split. Stretch: Qwen2.5-0.5B, zero-shot (0.429) and LoRA (0.493) | **0.548** | The judge is weak on CONTRADICT (F1 0.30). The dev split was over-optimistic (0.636) and unstable: we switched to grouped 5-fold CV |
| **2** | Diagnosis on CV; **pre-registered** three hypotheses with a rule fixed in advance (p < 0.05 **and** gain ≥ 0.07). Dense retriever, k = 3 | J1.5 0.572 · **H1** 3B zero-shot 0.571 ✗ · **H2** 3B few-shot 0.612 ✗ · **H3** 1.5B **contrastive LoRA 0.680** ✓ | Bigger model alone and better prompts didn't clear the bar. Contrastive fine-tuning did (+0.108) |
| **3** | Same recipe on Qwen2.5-3B (CV 0.692). Rejected on CV: judge ensembles, "trap-abstract" training. Pre-registered **H4** | **0.716** (H4 not significant, p = 0.19) | The team switched to the 3B judge as a documented post-hoc deviation |
| **4B v1** | Moved to **Qwen3-4B on a Colab T4**. The fine-tuned 4B is the only judge | **0.761** | Quick run: the 4B read **whole abstracts** far better than the 3 selected sentences (CV 0.792 vs 0.633), so the judge now reads whole abstracts and the evidence agent only picks the quotes |
| **4B v2 (final)** | LoRA **trained on whole abstracts** (v1 trained on selected sentences but read whole ones); **decision rule chosen on CV** | **0.777** | Distractor false alarms halved (36 → 18). **vs the 3B: +0.062 [+0.010, +0.115], p = 0.009** |
| **Check** | Ensembles of 3B / v1 / v2 and retrieval features in the rule, tested on CV | — | No gain beyond noise: rejected. v2 stays final |

### Key design decisions

| Decision | Alternative we compared | Why we chose it (evidence) |
|---|---|---|
| Multi-agent pipeline with a supervisor | One prompt with all abstracts (B2) | Each stage can be measured and debugged on its own; quotes, abstention and explanations come for free. B2 is as accurate (0.745 vs 0.777) but explains nothing |
| Grouped 5-fold CV, frozen test set | One 25% dev split | The dev split overestimated (0.636 vs CV 0.565) and gave unstable τ and k |
| Dense retriever, k = 3 | BM25, hybrid, ± re-ranker; k = 1, 5 | Best CV Recall@3. The re-ranker and k = 5 added nothing end to end |
| Read answer probabilities, don't parse text | Free-text generation + parsing | No parsing failures; enables calibration, abstention and a learned decision rule |
| Contrastive LoRA judge | Bigger zero-shot model; few-shot prompting | The only change that cleared the pre-registered bar (+0.108); fixes direction blindness (both twins of a pair right: 36% for the zero-shot 1.5B judge → 79% for the final judge) |
| Qwen3-4B, fp16, on a free T4 | Qwen2.5-1.5B / 3B; quantised 4-bit | Within the brief's ≤ 4B limit. 0.680 → 0.716 → 0.777 as the judge improved. fp16 keeps exact scores |
| Judge reads the whole abstract | Judge reads only the ≤ 3 selected sentences | 0.777 vs 0.764 (A1); the 4B uses the full context well |
| Train the LoRA on whole abstracts | Train on selected sentences | Matches what the judge sees at test time; false alarms 36 → 18 |
| Learned aggregator, chosen on CV | Most-confident-abstract rule | CV 0.773 vs 0.761 |
| Abstain when unsure | Always answer | 65% coverage at 0.887 accuracy: the first version to meet the 0.85 target |

## 5. Evaluation (frozen 300-claim test set)

| System | Accuracy | Macro-F1 | F1 CONTRADICT | Tokens / claim |
|---|---|---|---|---|
| Majority class | 0.413 | 0.195 | 0.000 | 0 |
| B1: judge only, no retrieval | 0.420 | 0.418 | 0.394 | 112 |
| B3: retrieve + DeBERTa-NLI | 0.507 | 0.501 | 0.485 | 919 |
| B2: retrieve + judge in one prompt | 0.750 | 0.745 | 0.709 | 1,168 |
| **Final system** | **0.787** | **0.777** | **0.723** | 5,187 |
| A1: judge reads only selected sentences | 0.773 | 0.764 | 0.707 | 4,310 |
| A2: k = 1 / k = 5 | 0.793 / 0.787 | 0.791 / 0.780 | 0.773 / 0.738 | 1,703 / 8,704 |
| A3: + cross-encoder re-ranker | 0.787 | 0.777 | 0.718 | 5,305 |
| A5: the earlier decision rule | 0.777 | 0.771 | 0.740 | 5,187 |

- **Per class (precision / recall / F1):**
  - SUPPORT 0.896 / 0.766 / 0.826;
  - CONTRADICT 0.712 / 0.734 / 0.723;
  - NEI 0.734 / 0.839 / 0.783.
- **Official SciFact metrics:** the AllenAI evaluator, re-run on our exports, matches our own metric code exactly
  (Δ = 0). Abstract label F1 0.657, label + rationale F1 0.579.
- **Stage decomposition (pair level):**
  - full pipeline 0.754;
  - gold abstract given 0.835;
  - gold rationale given 0.814.
- **Faithfulness:** removing the quoted sentences flips 47% of verdicts, against 4% for removing random sentences
  (p ≈ 7e-25). The quotes really drive the verdict.
- **Robustness:**
  - negated claims flip correctly 90–94% of the time;
  - on hard distractor abstracts the judge says NEI 85% of the time.
- **Calibration:** ECE 0.028.
- **Out of domain:** Climate-FEVER 0.595, against 0.400 for DeBERTa.

## 6. Where it still fails (error analysis, 64 failures)

| Failures | Stage |
|---|---|
| 30 | **Judge wrong on the right evidence.** In 23 of them it said NEI on the correct abstract: it is now slightly too cautious |
| 18 | **False alarm on a distractor abstract** |
| 16 | **Retrieval:** the right abstract was not in the top 3 |

Some confident "errors" look like **gaps in SciFact's labels** (e.g. *"CRP is not predictive of mortality after CABG"*:
gold NEI, but the retrieved abstract says CRP predicts mortality). A blind label audit is prepared for the team to complete.

## 7. Limitations and ethics
- **Closed corpus:** a closed library of 5,183 curated abstracts. *NEI* means "not in these abstracts", not "false".
- **Abstracts only:** no full papers, no study-quality weighting, no publication dates. Not medical advice.
- **Test-set use:** the same 300-claim test set was scored in every round. Rounds 2 and 3 were pre-registered; the
  switch to the 3B judge and the 4B design changes were made after earlier test results were known.
- **Single seed:** each fine-tuned adapter was trained with one seed. The v2 gain over v1 (+0.016) is not significant.
- **Near-duplicates:** on test claims with a near-duplicate in the training pool, the system scores 0.834; on the
  others, 0.745.
- **Risk:** a confident wrong verdict could lend false authority to a claim. The system therefore shows its evidence,
  quotes verbatim, and abstains when unsure.

## 8. The website
**`website/`** is the public face of the project: a React + TypeScript + Vite + Tailwind site for GitHub Pages.
- **Showcase mode (no GPU needed):** visitors can try all 300 test claims, replayed stage by stage from the final run. They see:
  - the retrieved abstracts, each sentence tinted by its evidence score;
  - the judge's probabilities, the verdict with its confidence gauge, and the verbatim quotes;
  - SciFact's expert label alongside.
- **Live mode:** paste the link printed by `Claim_Checker_app/Colab_launch_api.ipynb` (a FastAPI backend on a Colab T4), and new
  claims stream in agent by agent, including the human-approval step.
- **Other pages:** *Twin claims* (same abstract, opposite claims), *Results* (metrics and the journey chart), and *How it
  works*.

Deploy with `.github/workflows/deploy-website.yml` (Settings → Pages → Source: GitHub Actions). Details: `website/README.md`.

## 9. The app (Module 4: agents, memory, human-in-the-loop, MCP)
**`Claim_Checker_app/`** turns the final system into a chat web app, built like the course's Relay Ops app
(`Agentic_app-…/`). It has:
- a live trace of every agent's step;
- short-term memory (*"email that report"*) and long-term memory (preferences);
- human approval before a high-risk tool (emailing a report);
- tools served locally or from an **MCP server**;
- a retrieval lab;
- the ablations as switches.

On the 300 test claims it reproduces the notebook's answers **exactly**: the same abstracts, evidence, judge scores,
verdicts and confidences.

```powershell
cd Claim_Checker_app
python check_setup.py --warm      # once: checks everything, pre-computes the demo examples
streamlit run app.py              # http://localhost:8501
```
Test claims are instant (their scores are cached). A brand-new claim takes about 8 s for the verdict plus about 25 s for
the explanation on an 8 GB laptop GPU, and a few seconds on a Colab T4 (`Colab_launch_app.ipynb`).
Details: `Claim_Checker_app/README.md`.

---

## Repository map

| Path | What it is |
|---|---|
| **`P08_Colab_Qwen3_4B_v2_executed.ipynb`** | **Final submission**: the 4B v2 notebook with all outputs (full run) |
| `P08_Colab_Qwen3_4B_v2.ipynb` | The same notebook to re-run (`QUICK_RUN = True` by default: a seeded sample with the saved adapters) |
| `website/` | The public website (React + Vite + Tailwind; GitHub Pages) with 300 pre-computed claims and a live mode |
| `Claim_Checker_app/` | The engine, the Streamlit app, and the website's API (`api/server.py`) with its Colab launchers |
| `diagrams/` | Architecture diagrams (PNG) |
| `.github/workflows/` | Builds and deploys the website to GitHub Pages |

This repository holds the final system only. The earlier rounds (0.548 → 0.716, see [§4](#4-how-we-got-here-the-journey-and-the-decisions))
and the model files (`P08_4B/`: LoRA adapters, embeddings, score caches) are kept on the team's Google Drive.

## Running the final notebook (Colab T4)
1. Put the `P08_4B` folder (adapters, indexes, caches) at `MyDrive/P08_4B/`.
2. Upload `P08_Colab_Qwen3_4B_v2.ipynb`, select **Runtime → T4 GPU**, and **Run all**.
3. If it prints the torchao message, restart the session once and **Run all** again.

| Mode | What it does |
|---|---|
| `QUICK_RUN = True` | A seeded sample of 150 CV + 40 test claims with the saved adapters; no training |
| `QUICK_RUN = False` | The full evaluation (the saved outputs). About 7–8 h from scratch, much less when the caches are on Drive |

## References
- **Data:** SciFact (Wadden et al., 2020, *Fact or Fiction: Verifying Scientific Claims*), `mteb/scifact`,
  `allenai/scifact_entailment`, `allenai/scifact`; Climate-FEVER (Diggelmann et al., 2020).
- **Models:** Qwen3-4B-Instruct-2507, Qwen2.5-0.5B/1.5B/3B-Instruct (Qwen team); BAAI bge-small-en-v1.5;
  ms-marco-MiniLM-L-6-v2; DeBERTa-v3 NLI cross-encoder.
- **Methods:**
  - BM25 (Robertson & Zaragoza, 2009); Reciprocal Rank Fusion (Cormack et al., 2009); LoRA (Hu et al., 2022);
  - ERASER faithfulness (DeYoung et al., 2020); contrast sets (Gardner et al., 2020);
  - hypothesis-only baselines (Gururangan et al., 2018); calibration (Guo et al., 2017);
  - selective classification (Geifman & El-Yaniv, 2017); MultiVerS (Wadden et al., 2022).
- **Course labs:** Module 2 Structured_Generation_Lab, Module 3 RAG_Pipeline_Lab, Module 4
  Multi_Agent_System_End_to_End, Module 6 Fine_Tuning_Lab; the course's Relay Ops `Agentic_app`.
- **Tools:** Hugging Face transformers / datasets / peft, sentence-transformers, rank-bm25, FAISS, LangGraph, MCP,
  Streamlit, React, Vite, Tailwind CSS.
