"""SciFact Claim Checker — Streamlit UI for the P08 multi-agent fact-checker (final system: fine-tuned Qwen3-4B judge).

Run:  streamlit run app.py
"""
import json
import time
import uuid

import pandas as pd
import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.store.memory import InMemoryStore

from app_examples import EXAMPLES
from claimcheck import config, data, model, pipeline, retrieval, tools
from claimcheck.graph import approval_config, build_system, new_turn, pending_approval
from claimcheck.mcp_client import server_is_up
from claimcheck.runner import AsyncRunner

st.set_page_config(page_title="SciFact Claim Checker", page_icon="🔬", layout="wide")

RETRIEVER_LABELS = {"dense": "dense — bge-small (final system)", "dense+rr": "dense + cross-encoder re-rank",
                    "hybrid": "hybrid — BM25 + dense (RRF)", "hybrid+rr": "hybrid + re-rank (the brief's design)",
                    "bm25": "BM25 (keywords)", "bm25+rr": "BM25 + re-rank"}
VIA_LABELS = {"local": "Local agent tools (in-process @tool)", "mcp": "MCP server (tools discovered over HTTP)"}


# ================================================================== long-lived objects (one per app process)
@st.cache_resource
def runtime():
    return {"runner": AsyncRunner(), "checkpointer": InMemorySaver(), "store": InMemoryStore(), "graphs": {}}


RT = runtime()


def get_graph(via: str):
    if via not in RT["graphs"]:
        RT["graphs"][via] = RT["runner"].run(build_system(via, RT["checkpointer"], RT["store"]))
    return RT["graphs"][via]


def gpu_line() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            return f"{p.name} · {p.total_memory / 2**30:.1f} GiB"
    except Exception:
        pass
    return "no CUDA GPU (CPU only)"


# ================================================================== session state
ss = st.session_state
ss.setdefault("thread_id", f"chat-{uuid.uuid4().hex[:8]}")
ss.setdefault("chat", [])          # [{"role", "content", "trace", "meta"}]
ss.setdefault("pending", None)     # a draft email waiting for approve / reject
ss.setdefault("queued", None)      # an example question clicked in the sidebar

# ================================================================== sidebar: settings + harness controls
with st.sidebar:
    st.title("🔬 SciFact Claim Checker")
    st.caption("P08 · G. Abhinav Reddy · Bhargav M · Anish Eda")
    js, es = model.judge_scorer(), model.evidence_scorer()
    st.success(f"Judge: Qwen3-4B + LoRA (`{config.ADAPTER_DIR.parent.name}/{config.ADAPTER_DIR.name}`)  \n"
               f"Model: **{model.status()}**  \nGPU: {gpu_line()}  \n"
               f"Cached scores: {len(js.cache):,} judge · {len(es.cache):,} evidence")
    st.caption("The model loads only when a claim is not cached (first time: a few minutes; downloads ~8 GB once).")

    st.subheader("Agents' tools")
    retriever_mode = st.selectbox("Retriever agent", list(RETRIEVER_LABELS), format_func=RETRIEVER_LABELS.get)
    via = st.radio("Tools come from", list(VIA_LABELS), format_func=VIA_LABELS.get)
    if via == "mcp":
        st.caption(f"✅ MCP server up at `{config.MCP_URL}`" if server_is_up()
                   else "MCP server not running yet — it starts on the first question (~30 s).")

    st.subheader("Final system ↔ ablations")
    k = st.radio("Abstracts per claim (k)", [1, 3, 5], index=1, horizontal=True)
    read = st.radio("Judge reads", ["full", "selected"], format_func={"full": "the whole abstract (final)",
                                                                       "selected": "only the ≤ 3 evidence sentences (A1)"}.get)
    rule = st.radio("Decision rule", ["learned", "v1"], format_func={"learned": "learned aggregator (final, chosen on CV)",
                                                                       "v1": "most confident abstract (first 4B run)"}.get)
    explain = st.toggle("Plain-English explanation (explainer agent)", value=True)
    abstain = st.toggle(f"Abstain when confidence < {pipeline.rule()['abstain_threshold']:.2f}", value=True)

    st.subheader("Long-term memory (store)")
    user_id = st.text_input("User id", value="team-p08")
    ns = ("users", user_id)
    if RT["store"].get(ns, "preferences") is None:
        RT["store"].put(ns, "preferences", {"report_to": "editor@factcheck.example", "sign_off": "— SciFact Claim Checker (P08)"})
    prefs = RT["store"].get(ns, "preferences").value
    report_to = st.text_input("Reports go to", value=prefs.get("report_to", ""))
    sign_off = st.text_input("Sign-off", value=prefs.get("sign_off", ""))
    if st.button("Save preferences"):
        RT["store"].put(ns, "preferences", {"report_to": report_to, "sign_off": sign_off})
        st.toast("Saved to the long-term store — every conversation of this user will use it.")

    st.subheader("Short-term memory (checkpointer)")
    st.caption(f"Conversation thread: `{ss.thread_id}`")
    if st.button("🆕 New conversation"):
        ss.thread_id, ss.chat, ss.pending = f"chat-{uuid.uuid4().hex[:8]}", [], None
        st.rerun()

    st.subheader("Limits")
    recursion_limit = st.slider("Max graph steps (recursion_limit)", 2, 50, config.RECURSION_LIMIT)

    st.subheader("Try these")
    for tag, q in EXAMPLES:
        if st.button(f"{tag}: {q}", key=f"ex-{q}", width="stretch"):
            ss.queued = q

run_cfg = {"configurable": {"thread_id": ss.thread_id, "user_id": user_id, "retriever": retriever_mode, "k": k, "read": read,
                            "rule": rule, "explain": explain, "abstain": abstain}, "recursion_limit": recursion_limit}


# ================================================================== running the graph with a live trace
def short(v, n=160):
    s = " ".join(str(v).split())
    return s if len(s) <= n else s[:n] + "…"


def title(d):
    return short(data.docs()[d]["title"], 80)


def describe(namespace, chunk) -> list:
    """Turn one `astream(..., subgraphs=True, stream_mode='updates')` event into readable trace lines."""
    lines, pad = [], "&nbsp;&nbsp;&nbsp;&nbsp;↳ "
    for node, update in chunk.items():
        update = update or {}
        if node == "__interrupt__":
            lines.append("⏸️ **approval** — graph paused before the high-risk tool, waiting for a human decision"); continue
        if node == "retriever_agent":
            lines.append(f"{pad}**retriever agent** calls `search_abstracts` ({via}, {retriever_mode}, k={k}):")
            lines += [f"{pad}&nbsp;&nbsp;#{i} `[{d}]` {title(d)} (score {s:.3f})" for i, (d, s) in enumerate(update.get("hits", []), 1)]
        elif node == "evidence_agent":
            for d, e in update.get("evidence", {}).items():
                top = ", ".join(f"[{i}] {e['scores'][i]:.2f}" for i in e["selected"])
                lines.append(f"{pad}**evidence agent** `[{d}]`: P(evidence) per sentence → keeps {top}")
        elif node == "judge_agent":
            for d, lp in update.get("doc_lps", []):
                p = pipeline.softmax(lp)
                lines.append(f"{pad}**judge agent** `[{d}]` ({'whole abstract' if read == 'full' else 'selected sentences'}): "
                             f"SUPPORT {p[0]:.2f} · CONTRADICT {p[1]:.2f} · NEI {p[2]:.2f}")
        elif node == "decision":
            lines.append(f"{pad}**decision** ({rule} rule) → **{update.get('verdict')}**, confidence {update.get('confidence', 0):.2f}"
                         f"{' → ABSTAIN' if update.get('abstained') else ''} · deciding abstract `{update.get('decisive_doc') or '—'}` · "
                         f"quotes verbatim: {update.get('quotes_verbatim')}")
        elif node == "supervisor":
            if "route" in update:
                lines.append(f"**supervisor** → routes to **{update['route']}** · wants_email={update.get('wants_email')}")
            elif update.get("report_draft"):
                lines.append("**supervisor** — writer reported back → the user asked for an email → **approval**")
            else:
                lines.append("**supervisor** — writer reported back → finish")
        elif node == "claim_checker":
            continue                                           # its inner steps are shown above
        elif node == "search_agent":
            lines.append(f"**search agent** calls `search_abstracts` ({via}) → {len(update.get('results', []))} abstracts")
        elif node == "writer":
            lines.append("**writer / explainer** → final answer written")
        elif node == "approval":
            lines.append(f"**approval** → email_status = `{update.get('email_status')}`")
    return lines


def run_graph(graph, graph_input, cfg):
    """Stream one run into a status box; return (trace lines, pending draft or None, seconds)."""
    trace, t0 = [], time.time()
    with st.status("Agents at work…", expanded=True) as box:
        try:
            events = graph.astream(graph_input, cfg, stream_mode="updates", subgraphs=True)
            for namespace, chunk in RT["runner"].iterate(events):
                for line in describe(namespace, chunk):
                    trace.append(line); box.markdown(line)
            pending = pending_approval(graph, cfg)
            box.update(label="Paused for approval" if pending else f"Done in {time.time() - t0:.1f} s", state="complete", expanded=False)
        except GraphRecursionError:
            pending = None; trace.append(f"🛑 Stopped by the harness: more than {recursion_limit} steps (recursion_limit).")
            box.update(label="Stopped by step limit", state="error")
        except Exception as e:
            pending = None; trace.append(f"❌ {type(e).__name__}: {e}")
            box.update(label="Error", state="error")
    return trace, pending, time.time() - t0


def finish_turn(graph, trace, pending, secs):
    values = graph.get_state(run_cfg).values
    meta = (f"route: {values.get('route', '?')} · retriever: {retriever_mode} · k={k} · judge reads: {read} · rule: {rule} · "
            f"tools: {via} · {secs:.1f} s")
    errored = trace and trace[-1].startswith(("🛑", "❌"))
    content = trace[-1] if errored else (values.get("final") or "_(no answer)_")
    ss.chat.append({"role": "assistant", "content": content, "trace": trace, "meta": meta})
    ss.pending = pending


def handle_question(question: str):
    ss.chat.append({"role": "user", "content": question})
    with st.spinner("Preparing agents (the MCP server may be starting)…"):
        try:
            graph = get_graph(via)
        except Exception as e:
            ss.chat.append({"role": "assistant", "content": f"❌ Could not build the agents: {e}", "trace": [], "meta": ""})
            return
    finish_turn(graph, *run_graph(graph, new_turn(question), run_cfg))


def handle_decision(decision: str):
    graph = get_graph(via)
    trace, pending, _ = run_graph(graph, None, approval_config(run_cfg, decision))
    status = graph.get_state(run_cfg).values.get("email_status", "?")
    text = (f"📧 Report **sent** to `{ss.pending['to']}`." if status == "sent" else "🚫 Email **rejected** — nothing was sent.")
    ss.chat.append({"role": "assistant", "content": text, "trace": trace, "meta": f"approval: {decision}"})
    ss.pending = pending


# ================================================================== main area
st.header("SciFact Claim Checker")
st.caption("Supervisor → Claim checker (Retriever → Evidence → Judge → Decision) or Search → Writer · fine-tuned Qwen3-4B judge · "
           "memory, human approval, MCP, RAG · test macro-F1 0.777, accuracy 0.787 on 300 frozen claims")

tab_chat, tab_claims, tab_lab, tab_graph, tab_hist, tab_out, tab_res = st.tabs(
    ["💬 Chat", "📚 Claims & corpus", "🔎 Retrieval lab", "🧭 Graph", "📜 History", f"📤 Outbox ({len(tools.OUTBOX)})", "📊 Results"])

with tab_chat:
    for msg in ss.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("trace"):
                with st.expander(f"Trace · {msg.get('meta', '')}"):
                    for line in msg["trace"]:
                        st.markdown(line)

    question = st.chat_input("Type a scientific claim to check, ask to find papers, or ask to email the report…",
                             disabled=ss.pending is not None)
    question = question or ss.queued
    ss.queued = None
    if question and ss.pending is None:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            handle_question(question)
        st.rerun()

    if ss.pending:
        with st.container(border=True):
            st.warning("**Human-in-the-loop:** the agents want to run a HIGH-RISK tool (`send_report`). Approve?")
            st.json(ss.pending)
            c1, c2 = st.columns(2)
            if c1.button("✅ Approve and send", type="primary", width="stretch"):
                handle_decision("approve")
                st.rerun()
            if c2.button("🚫 Reject", width="stretch"):
                handle_decision("reject")
                st.rerun()

with tab_claims:
    st.subheader("The 300 frozen test claims")
    st.caption("SciFact dev split, the test set of every result in the notebooks. Their scores are cached, so checking one is instant.")
    c = data.claims()
    df = pd.DataFrame([{"id": i, "claim": c[i]["claim"], "gold label": c[i]["label"]} for i in data.test_ids()])
    f1, f2 = st.columns([3, 1])
    q = f1.text_input("Filter claims", "")
    lab = f2.selectbox("Gold label", ["all", "SUPPORT", "CONTRADICT", "NEI"])
    view = df[df.claim.str.contains(q, case=False, regex=False)] if q else df
    view = view if lab == "all" else view[view["gold label"] == lab]
    st.dataframe(view, hide_index=True, width="stretch", height=300)
    pick = st.selectbox("Check one of these in the chat", view.claim.tolist()) if len(view) else None
    if pick and st.button("Check this claim", type="primary"):
        ss.queued = pick
        st.toast("Sent to the chat tab.")
    st.subheader("Read an abstract")
    doc_id = st.text_input("Abstract id (as shown in a trace)", "23349986")
    d = data.docs().get(doc_id.strip())
    if d:
        st.markdown(f"**{d['title']}**")
        for i, s in enumerate(d["sents"]):
            st.markdown(f"`[{i}]` {s}")
    elif doc_id:
        st.info("No abstract with that id.")

with tab_lab:
    st.subheader("Look inside the retriever")
    st.caption("The notebook's §5a: BM25 and dense (bge-small) first stages, RRF hybrid, cross-encoder re-ranking of the top 20. "
               "For a SciFact claim, the gold abstracts are marked ✓.")
    q = st.text_input("Claim or query", value="Dexamethasone decreases risk of postoperative bleeding.")
    if st.button("Search", type="primary") and q:
        with st.spinner("Building the index / loading the retrieval models (first time only)…"):
            index = retrieval.get_index()
        cid = data.find_claim(q); gold = set(data.claims()[cid]["evidence_docs"]) if cid else set()
        if cid:
            st.caption(f"SciFact claim {cid} · gold label {data.claims()[cid]['label']} · gold abstracts {sorted(gold) or '—'}")
        cols = st.columns(3)
        for i, m in enumerate(config.RETRIEVERS):
            with cols[i % 3]:
                st.markdown(f"**{RETRIEVER_LABELS[m]}**")
                st.dataframe(pd.DataFrame([{"": "✓" if dd in gold else "", "doc": dd, "score": round(s, 3), "title": title(dd)}
                                           for dd, s in index.retrieve(q, m, 5)]), hide_index=True, width="stretch")

with tab_graph:
    st.subheader("The system as a LangGraph graph")
    st.caption("Dotted edges are decided at run time (the supervisor's Command(goto=...)); solid edges are fixed. "
               "The graph pauses before `approval` (human-in-the-loop).")
    if st.button("Draw the graphs"):
        try:
            graph = get_graph(via)
        except Exception as e:
            st.error(f"Could not build the agents: {e}")
        else:
            st.write("Tools in use:", graph.tool_plan)
            for name, g in [("Main graph", graph)] + list(graph.agents.items()):
                st.markdown(f"**{name}**")
                try:
                    st.image(g.get_graph().draw_mermaid_png())        # uses mermaid.ink, needs internet
                except Exception:
                    st.code(g.get_graph().draw_mermaid(), language="text")

with tab_hist:
    st.subheader("Checkpoint history of this conversation")
    st.caption("Every step is checkpointed — the raw material for debugging, replay and evaluation. Newest first.")
    graph = next(iter(RT["graphs"].values()), None)        # all modes share one checkpointer, so any graph can read it
    if graph is None:
        st.info("Ask a question first.")
    else:
        rows = [{"step": s.metadata.get("step"), "next": ", ".join(s.next) or "END", "route": s.values.get("route", ""),
                 "claim": short(s.values.get("claim", ""), 60), "verdict": s.values.get("verdict", ""),
                 "messages": len(s.values.get("messages", [])), "email": s.values.get("email_status", "")}
                for s in graph.get_state_history({"configurable": {"thread_id": ss.thread_id}})]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

with tab_out:
    st.subheader("Outbox")
    st.caption("`send_report` writes here instead of a real mail server. It only runs after a human approves.")
    if tools.OUTBOX:
        st.dataframe(pd.DataFrame(tools.OUTBOX[::-1]), hide_index=True, width="stretch")
    else:
        st.info("No emails sent yet. Try: “… Email the report to the editor.”")

with tab_res:
    st.subheader("Results of the final system (P08_Colab_Qwen3_4B_v2.ipynb, 300 frozen test claims)")
    res = config.ARTEFACTS_DIR / "v2" / "results_4b_v2_full.csv"
    if res.exists():
        t = pd.read_csv(res)
        st.dataframe(t.round(3), hide_index=True, width="stretch")
    r = pipeline.rule()
    st.caption(f"Decision layer: learned aggregator chosen on CV (CV macro-F1 {r['cv_macro_f1']:.3f}; per rule "
               f"{', '.join(f'{k} {v:.3f}' for k, v in r['rule_cv'].items())}), temperature {r['temperature']}, "
               f"abstain threshold {r['abstain_threshold']:.3f}.")
    diag = config.APP_DIR.parent / "diagrams"
    for f in sorted(diag.glob("0[1-4]_*.png")) if diag.exists() else []:
        st.image(str(f), caption=f.stem.replace("_", " "))
