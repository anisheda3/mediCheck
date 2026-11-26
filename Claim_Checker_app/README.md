# SciFact Claim Checker — a multi-agent application

**P08 · Team:** G. Abhinav Reddy (S20230030379) · Bhargav M (S20230030371) · Anish Eda (S20230030377)

This app takes our final system from **`P08_Colab_Qwen3_4B_v2.ipynb`** (fine-tuned Qwen3-4B judge, test macro-F1 0.777, accuracy
0.787 on 300 frozen claims) and turns it into a web application with a chat window. It follows the course's Relay Ops app
(Module 4, `Agentic_app`): the same harness (memory, human approval, MCP, live trace, recursion limit, checkpoint history),
with our agents in place of the Relay Ops ones. Everything runs on your own computer, and no API key is needed.

You can type a claim, for example *"Dexamethasone decreases risk of postoperative bleeding."*. The app:
1. retrieves abstracts from SciFact's 5,183;
2. picks the evidence sentences;
3. judges each abstract with the fine-tuned model;
4. decides **SUPPORT / CONTRADICT / NOT ENOUGH INFO** (or says it is not sure);
5. quotes the evidence word for word and explains the verdict in plain English.

The pipeline is the notebook's own code with the notebook's own adapter, embeddings and decision rule. **On the 300 test claims
it reproduces the notebook exactly**: the same retrieved abstracts, evidence sentences, judge scores, verdicts and confidences
(`tests/test_core_vs_notebook.py`).

```
                       ┌──────────────┐ ◄─────────────────────────────────────────────────────┐
    you (Streamlit) ─► │  Supervisor  │ ─► END   or ─► Approval ─► send_report ─► END          │
                       └──────┬───────┘     (a human approves the email)                       │
                 routes to ONE│ specialist                                                     │
             ┌────────────────┴──────────────────────────────┐                                 │
             ▼                                               ▼                                 │
   ┌──────────────────────────────────────────┐   ┌──────────────────────┐                     │
   │ Claim checker (subgraph, the final system)│   │     Search agent     │                     │
   │  Retriever agent  search_abstracts  (tool)│   │ search_abstracts     │                     │
   │  Evidence agent   Qwen3-4B P(Yes)/sentence│   │ (local or MCP)       │                     │
   │  Judge agent      Qwen3-4B + LoRA         │   └──────────┬───────────┘                     │
   │  Decision         learned aggregator      │              │                                 │
   └────────────────────┬─────────────────────┘              │                                 │
                        └───────────────┬────────────────────┘                                 │
                                        ▼                                                      │
                                ┌───────────────┐        final answer                          │
                                │Writer/Explainer│ ────────────────────────────────────────────┘
                                └───────────────┘
  Harness: checkpointer (short-term memory) · store (long-term memory) · approval breakpoint (human-in-the-loop)
           · MCP tool discovery · recursion limit · live trace · checkpoint history
```

---

## 1. What you need

| | Requirement | How to check |
|---|---|---|
| 1 | **Python 3.10 or newer** | `python --version` |
| 2 | The final notebook's **artefacts folder**: the `P08_4B` folder from Google Drive, with `artefacts/lora_4b_full/all_cv/` (the fine-tuned adapter), `bge_corpus.npy` and the `cache_*.jsonl` score caches | `E:\GroupProjectGenAi\P08_4B\artefacts` on our laptop |
| 3 | About **10 GB of free disk** for Qwen3-4B (~8 GB, downloaded once) and the two small retrieval models | — |
| 4 | An internet connection **for the first run only** | — |
| 5 | A GPU is optional. On an **8 GB laptop GPU**, part of the fp16 model is kept in RAM (16 GB+ RAM recommended). On a **Colab T4** it fits entirely (see section 3b). | — |

The app looks for the artefacts in `../P08_4B/artefacts` (next to this folder). Set `CLAIM_ARTEFACTS` to use another location.

---

## 2. Set up (one time)

Run all commands from inside this folder (`Claim_Checker_app`).

**Step 1 — Use an environment with Python 3.10+.** On our laptop this is the course's `ml_env` (it already has torch with
CUDA). Everywhere else, create a venv:
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows (PowerShell);  macOS/Linux: source .venv/bin/activate
```

**Step 2 — Install the packages.**
```bash
pip install -r requirements.txt
```
In `ml_env`, install only what is missing, with a constraints file so pip cannot replace the CUDA torch:
```bash
pip freeze > constraints.txt
pip install streamlit mcp langchain-mcp-adapters -c constraints.txt
```

**Step 3 — Check the setup.**
```bash
python check_setup.py            # quick: data, artefacts, retrieval == the Colab run, a cached claim, the MCP server
python check_setup.py --warm     # also loads Qwen3-4B (downloads ~8 GB once), checks a new claim, and pre-computes
                                 # the explanations of the sidebar examples so the demo is instant
```
Every line should say `[ OK ]`. If one says `[FAIL]`, the next line tells you how to fix it.

---

## 3. Run the app

```bash
streamlit run app.py
```
Your browser opens at **http://localhost:8501**. Press `Ctrl+C` in the terminal to stop it.

**How fast is it?**

| What you ask | Time |
|---|---|
| A claim from the 300 frozen test claims (e.g. every ✅/❌ example in the sidebar) | **Instant.** Every model score was cached by the Colab run, so the model does not have to run. |
| A brand-new claim | The model runs: the evidence agent reads every sentence of the 3 abstracts, the judge reads the 3 abstracts, and the explainer writes. Roughly 20–60 s on an 8 GB laptop GPU, a few seconds on a T4. The answer is cached, so asking again is instant. |
| The first new claim after starting the app | Add the time to load the model (up to a few minutes). |

### 3b. Run it on a Colab T4 instead

1. Copy this folder into `MyDrive/P08_4B/` (next to `artefacts/`).
2. Open **`Colab_launch_app.ipynb`** in Colab, select a T4, and run the cells.
3. The last cell prints a `https://….trycloudflare.com` link to the app.

---

## 4. Try it yourself: a guided test

Work through these in order. Each one is also a button under **"Try these"** in the sidebar. After each answer, open **"Trace"**
under it to see which agent ran, which tool it called, and what each one decided.

| # | Ask this | What you should see | What it shows |
|---|---|---|---|
| 1 | *Dexamethasone decreases risk of postoperative bleeding.* | **CONTRADICT** (0.95), deciding abstract `23349986`, the quote *"…was associated with an increased risk of postoperative bleeding"* | The full pipeline. The trace shows the 3 retrieved abstracts, each sentence's evidence score, the judge's S/C/N probabilities per abstract, and the decision |
| 2 | *Radioiodine treatment of non-toxic multinodular goitre reduces thyroid volume.* | **SUPPORT** | A correct SUPPORT, with the quoted numbers |
| 2b | *CX3CR1 on the Th2 cells promotes T cell survival* and then *… impairs T cell survival* | **SUPPORT**, then **CONTRADICT** | SciFact's twin claims: the same abstract, opposite directions. The contrastive fine-tuning is what makes the judge tell them apart |
| 3 | *CRP is not predictive of postoperative mortality following CABG surgery.* | **CONTRADICT**, while SciFact's gold label is NEI | An honest failure, and a probable gap in the gold labels: the cited abstract does say CRP predicts mortality |
| 4 | *Vitamin D supplementation reduces the risk of bone fractures in older adults.* | **NEI** | A claim that is not in SciFact: the model runs live. Nothing in the corpus settles it, and the system says so instead of guessing |
| 5 | *Find papers about pioglitazone and cancer risk* | A list of abstracts | The supervisor routes to the **search agent** instead of the claim checker |
| 6 | *Hypoglycemia increases the risk of dementia. Email the report to the editor.* | **SUPPORT**, then an **approval box** with the draft email | **Human-in-the-loop**: the graph pauses before the high-risk `send_report` tool. Click **Approve**: the email appears on the **Outbox** tab |
| 7 | *Email that report to the editor.* | The approval box again, with the previous report | **Short-term memory**: "that report" is the previous answer, kept by the checkpointer. Click **Reject**: nothing is sent |

Then flip the switches in the sidebar and ask a question again. Each switch is one of the notebook's ablations, run live:

| Switch | What changes | In the notebook (test macro-F1) |
|---|---|---|
| **Retriever agent** → hybrid + re-rank, or BM25 | Other abstracts may be retrieved; compare on the **Retrieval lab** tab | A3 re-ranker 0.777 = final 0.777 |
| **Abstracts per claim** → 1 or 5 | Fewer or more abstracts judged | A2: k = 1 0.791, k = 5 0.780 |
| **Judge reads** → only the ≤ 3 evidence sentences | The judge sees less context | A1 0.764 |
| **Decision rule** → most confident abstract | The first 4B run's rule instead of the learned aggregator | A5 0.771 |
| **Abstain** off | The system always answers, even when unsure | Abstaining: 65% coverage at 0.887 accuracy |
| **Tools come from → MCP server** | Same answers. The trace shows `search_abstracts` coming **from the MCP server** (the first question takes ~30 s longer while the server starts) | — |
| **Long-term memory**: change *Sign-off*, **Save preferences**, **New conversation** | The new sign-off appears even in a new conversation: it lives in the **store** | — |
| **Limits**: *Max graph steps* = 2 | *"Stopped by the harness"*: the recursion limit protects against loops | — |

Only the 300 test claims with the final settings are pre-computed. A switch combination the notebook never ran makes the model
run, the same as a new claim.

### The other tabs

| Tab | What it shows |
|---|---|
| **📚 Claims & corpus** | The 300 frozen test claims with their gold labels (filter, then *Check this claim*), and any abstract by id |
| **🔎 Retrieval lab** | One query through all six retrieval configurations side by side, with the gold abstracts marked ✓ for SciFact claims |
| **🧭 Graph** | Diagrams of the main graph and of the claim-checker subgraph (they need internet; without it you get Mermaid text) |
| **📜 History** | Every checkpoint of the current conversation |
| **📤 Outbox** | Reports that `send_report` "sent". Each one was approved by a human |
| **📊 Results** | The notebook's results table, the decision layer's CV numbers, and the architecture diagrams |

---

## 5. Using the MCP server on its own

The retrieval side is an ordinary MCP server that any MCP client can use. The language model stays in the app.

```bash
python mcp_server/scifact_server.py                     # HTTP on 127.0.0.1:8766/mcp (the app starts it for you)
python mcp_server/scifact_server.py --transport stdio   # for Claude Desktop, IDEs, the MCP Inspector
```

| It exposes | Name | What it does |
|---|---|---|
| Tool | `search_abstracts` | Searches the 5,183 abstracts (`dense`, `bm25`, `hybrid`, each optionally `+rr`), top k |
| Tool | `read_abstract` | One abstract with its numbered sentences |
| Tool | `list_retrievers` | The six retrieval configurations |
| Resource | `abstract://{doc_id}` | One abstract |
| Resource | `claims://test` | The 300 frozen test claims with their gold labels |

Inspect it with the official MCP Inspector (needs Node.js): `npx @modelcontextprotocol/inspector python mcp_server/scifact_server.py --transport stdio`

---

## 6. How the code is organised

```
Claim_Checker_app/
├── app.py                     Streamlit UI: chat, live trace, approval box, tabs
├── app_examples.py            The sidebar's "Try these" questions
├── check_setup.py             Checks the setup and tells you how to fix problems (--full, --warm)
├── Colab_launch_app.ipynb     Runs the app on a Colab T4 behind a Cloudflare tunnel
├── requirements.txt
├── data/                      Exported from the final notebook: the 5,183 abstracts with their original sentence splits,
│   │                          the 1,109 labelled claims, the frozen test ids, tau, and the fitted decision rule
│   └── cache/                 New model calls made by the app (the notebook's own caches are read from the artefacts)
├── mcp_server/
│   └── scifact_server.py      MCP server: search_abstracts, read_abstract, list_retrievers
├── tests/                     test_core_vs_notebook.py · test_graph.py [--mcp] · test_app_ui.py
└── claimcheck/                The system itself; no UI code in here
    ├── config.py              Models, paths, pipeline settings, MCP port, risky-tool list
    ├── data.py                The SciFact documents and claims
    ├── retrieval.py           Retriever agent's tool: BM25 + dense (bge-small) → RRF → cross-encoder re-rank
    ├── model.py               Qwen3-4B + LoRA: choice scoring with disk caches, generation, GPU/CPU-offload loading
    ├── pipeline.py            Evidence agent, judge agent, decision rules, explainer (the notebook's functions)
    ├── tools.py               Local agent tools: search_abstracts, read_abstract, send_report
    ├── mcp_client.py          Starts the MCP server and discovers its tools
    ├── graph.py               Supervisor, claim-checker subgraph, search agent, writer, approval: the LangGraph system
    └── runner.py              Runs the async graph from Streamlit's synchronous script (from the course app)
```

Where each idea comes from:

| Idea | Source | File / function |
|---|---|---|
| Retrieval: BM25, dense, RRF, cross-encoder re-rank, Recall@k | Module 3 RAG_Pipeline_Lab; notebook §5a | `retrieval.py → Retriever` |
| Structured output by scoring the allowed answers | Module 2 Structured_Generation_Lab; notebook §4 | `model.py → ChoiceScorer` |
| Evidence agent, judge agent, explainer, supervisor rules | Notebook §5b | `pipeline.py` |
| Contrastive LoRA judge on whole abstracts | Notebook §5c (Module 6 Fine_Tuning_Lab) | `artefacts/lora_4b_full/all_cv` |
| Learned decision rule, temperature, abstain threshold (chosen on CV) | Notebook §6.3, §6.8 | `data/decision_rule.json`, `pipeline.py → learned_rule` |
| Shared state, supervisor with `Command(goto=...)`, specialist subgraph | Module 4 Lab 1, Section C | `graph.py → CheckState, supervisor, claim_checker` |
| Short-term memory (checkpointer) and long-term memory (store) | Module 4 Lab 1, Section D | `app.py → runtime()`, `graph.py → user_prefs, last_report` |
| Human-in-the-loop before a high-risk tool | Module 4 Lab 1, Section E | `graph.py → approval`, `app.py → handle_decision` |
| MCP tool discovery | Module 4 Lab 1 F, Lab 2 | `mcp_client.py`, `mcp_server/scifact_server.py` |
| Streaming trace, recursion limit, checkpoint history | Module 4 Lab 1, Section G | `app.py → run_graph`, History tab |
| Harness structure, async runner, setup check | The course's Relay Ops app | `app.py`, `runner.py`, `check_setup.py` |

You can also use the system without the UI, for example in a notebook:
```python
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from claimcheck.graph import build_system, new_turn

graph = await build_system("local", InMemorySaver(), InMemoryStore())
out = await graph.ainvoke(new_turn("Dexamethasone decreases risk of postoperative bleeding."),
                          {"configurable": {"thread_id": "t1", "user_id": "me"}})
print(out["verdict"], out["confidence"], out["quotes"])
```

---

## 7. Design notes

| Decision | Why | Where |
|---|---|---|
| The claim checker is a fixed pipeline of agents, not a ReAct loop | The brief's design (retriever → evidence → judge → explainer, with a supervisor). Each stage is measured on its own in the notebook, and the scores must match the notebook | `graph.py → claim_checker` |
| Verdicts come from the judge's token probabilities, never from parsed text | No parsing errors. The decision rule needs probabilities, and calibration and abstention need a confidence | `model.py → ChoiceScorer.score` |
| One model in memory | Judge = Qwen3-4B with the adapter on; evidence agent and explainer = the same model with the adapter switched off | `model.py → disable_adapter` |
| The notebook's caches are read, under the notebook's keys | The 300 test claims are instant and identical to the reported results; new calls go to `data/cache/` | `model.py → judge_scorer, evidence_scorer` |
| A SciFact claim is used in the dataset's exact wording | A typed claim that differs only in its final full stop would otherwise miss the cache | `graph.py → supervisor` |
| Routing and "email" are rules on the latest message | The course app's lesson: put rules around the decisions that matter. An email request in an earlier turn must never trigger approval again | `graph.py → supervisor, split_request` |
| Human approval via a breakpoint before `approval` | `interrupt()` needs Python 3.11+ inside async graphs; a breakpoint works on 3.10 and the UI is the same | `graph.py → interrupt_before`, `approval_config` |
| Dense search as an exact NumPy inner product | The same result as faiss's `IndexFlatIP`, without faiss's DLL, which a Windows security policy blocked on our laptop | `retrieval.py → dense_search` |

---

## 8. Settings

| Variable | Default | Meaning |
|---|---|---|
| `CLAIM_ARTEFACTS` | `../P08_4B/artefacts` | The final notebook's artefacts folder |
| `CLAIM_GPU_GB` | automatic | GPU memory for the model; the rest goes to RAM. Lower it (e.g. `5`) if you see out-of-memory errors |
| `CLAIM_MCP_PORT` | `8766` | Port of the MCP server (the course app uses 8765) |
| `CLAIM_LLM` | `Qwen/Qwen3-4B-Instruct-2507` | The base model (the adapter was trained on it; don't change it unless you retrain) |

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `check_setup.py` says the artefacts are missing | Point `CLAIM_ARTEFACTS` to the `P08_4B/artefacts` folder downloaded from Drive |
| A new claim is slow | Expected on an 8 GB GPU (part of the model is in RAM). Use the Colab launcher for fast live claims, or run `check_setup.py --warm` before a demo |
| CUDA out of memory | Close other GPU programs, or start with `CLAIM_GPU_GB=5 streamlit run app.py` |
| MCP mode: *"The MCP server exited during start-up"* | Read `mcp_server.log`. If port 8766 is in use, set `CLAIM_MCP_PORT=8767` |
| *"Stopped by the harness"* | The *Max graph steps* slider is too low. 25 is the default |
| The Graph tab shows text instead of pictures | The diagrams are drawn by mermaid.ink, which needs internet |

Memory (conversations, preferences, outbox) is kept in RAM, so it resets when you restart the app.
