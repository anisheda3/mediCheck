"""The multi-agent system and its harness: the notebook's agent graph, plus the Module 4 harness (memory, human approval, MCP).

   user ──► Supervisor ──► Claim checker ─ Retriever agent ─► Evidence agent ─► Judge agent ─► Decision ──┐
               ▲     └───► Search agent  (find abstracts on a topic)                                    ──┤
               │                                                                                          ▼
               └─────────────────────────────────────── Writer (explainer) ◄─────────────────────────────┘
   Supervisor (2nd visit) ──► END,  or ──► Approval (human-in-the-loop) ──► send_report ──► END

The claim checker is the final system of P08_Colab_Qwen3_4B_v2.ipynb (fine-tuned Qwen3-4B judge reading whole abstracts,
learned decision rule), run as a LangGraph subgraph. Settings that the notebook compared as ablations can be switched per
question through config["configurable"]: retriever, k, what the judge reads, the decision rule, explanation, abstention.
Tools come from the app ("local") or are discovered from the MCP server ("mcp").
"""
import asyncio
import json
import re

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.store.base import BaseStore
from langgraph.types import Command

from . import config, data, pipeline, tools
from .config import RISKY_TOOLS
from .mcp_client import get_mcp_tools


# ================================================================== shared state
class CheckState(MessagesState):
    route: str              # "check", "search" or "email" (chosen by the supervisor)
    wants_email: bool       # did the LATEST message ask for the result to be emailed?
    claim: str              # the claim (or search query) of this turn
    hits: list              # [(doc_id, retrieval score)]
    evidence: dict          # doc_id -> {"selected": [...], "scores": [...]}
    doc_lps: list           # [[doc_id, (log P(S), log P(C), log P(N))]]
    verdict: str
    confidence: float
    decisive_doc: str
    quotes: list
    quotes_verbatim: bool
    abstained: bool
    results: list           # the search agent's findings
    explanation: str        # the explainer's two sentences ("" when switched off)
    explanation_verbatim: bool
    final: str              # the writer's answer
    last_report: str        # the previous answer, kept across turns (short-term memory: "email that report")
    report_draft: dict      # the email the human is asked to approve
    approval_decision: str  # written by the human (the UI) while the graph is paused: "approve" / "reject"
    email_status: str       # "", "sent", "rejected"


PER_TURN = {"final": "", "route": "", "wants_email": False, "claim": "", "hits": [], "evidence": {}, "doc_lps": [],
            "verdict": "", "confidence": 0.0, "decisive_doc": "", "quotes": [], "quotes_verbatim": True, "abstained": False,
            "results": [], "explanation": "", "explanation_verbatim": True, "report_draft": {}, "approval_decision": "",
            "email_status": ""}


def new_turn(text: str) -> dict:
    """Input for one user turn: the new message, with the per-turn fields reset (last_report is kept)."""
    return {"messages": [HumanMessage(text)], **PER_TURN}


def settings(cfg: RunnableConfig) -> dict:
    c = cfg.get("configurable", {})
    return {"retriever": c.get("retriever", config.RETRIEVER), "k": int(c.get("k", config.K)), "read": c.get("read", "full"),
            "rule": c.get("rule", "learned"), "explain": c.get("explain", True), "abstain": c.get("abstain", True)}


def user_prefs(cfg: RunnableConfig, store: BaseStore) -> dict:
    """Long-term memory: per-user preferences, shared by every conversation."""
    item = store.get(("users", cfg["configurable"].get("user_id", "anonymous")), "preferences")
    return item.value if item else {}


def last_user_message(state) -> str:
    return next(m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage))


def tool_text(out) -> str:
    """MCP tools return content blocks; local tools return a string. Normalise both to text."""
    if isinstance(out, str):
        return out
    if isinstance(out, list):
        return " ".join(b.get("text", "") if isinstance(b, dict) else str(getattr(b, "text", b)) for b in out)
    return str(getattr(out, "content", out))


# ================================================================== routing rules (the supervisor's harness)
EMAIL_RE = re.compile(r"\b(email|e-mail|mail|send|forward)\b", re.I)
SEARCH_RE = re.compile(r"^\s*(find|search|show|list|look\s*up|get|give me)\b|\b(papers?|studies|articles?|abstracts?|literature|"
                       r"publications?)\s+(about|on|for|regarding)\b", re.I)


def split_request(text: str) -> tuple:
    """(the claim / query part, the email instruction part) of the latest message."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    keep = [p for p in parts if not EMAIL_RE.search(p)]
    return " ".join(keep), " ".join(p for p in parts if EMAIL_RE.search(p))


# ================================================================== the system
async def build_system(tools_via: str = "local", checkpointer=None, store=None):
    """Assemble the multi-agent graph; tools_via = "local" (in-process @tool) or "mcp" (discovered from the MCP server)."""
    available = await get_mcp_tools() if tools_via == "mcp" else {t.name: t for t in (tools.search_abstracts, tools.read_abstract)}
    search_tool = available["search_abstracts"]

    async def run_search(query: str, retriever: str, k: int) -> list:
        out = json.loads(tool_text(await search_tool.ainvoke({"query": query, "retriever": retriever, "k": k})))
        if isinstance(out, dict) and "error" in out:
            raise ValueError(out["error"])
        return out

    # ---------- the claim checker (the notebook's pipeline), as its own subgraph
    async def retriever_agent(state: CheckState, config: RunnableConfig):
        s = settings(config)
        hits = await run_search(state["claim"], s["retriever"], s["k"])
        return {"hits": [[h["doc_id"], h["score"]] for h in hits]}

    async def evidence_agent(state: CheckState):
        docs = [d for d, _ in state["hits"]]
        scores = await asyncio.to_thread(pipeline.sentence_scores, state["claim"], docs)
        return {"evidence": {d: {"selected": pipeline.select(scores[d]), "scores": [round(x, 3) for x in scores[d]]} for d in docs}}

    async def judge_agent(state: CheckState, config: RunnableConfig):
        read_full = settings(config)["read"] == "full"
        def score():
            return [[d, pipeline.judge_lp(state["claim"], d, None if read_full else state["evidence"][d]["selected"])]
                    for d, _ in state["hits"]]
        return {"doc_lps": await asyncio.to_thread(score)}

    async def decision(state: CheckState, config: RunnableConfig):
        s = settings(config)
        verdict, conf, d, _ = pipeline.decide(state["doc_lps"], s["rule"], calibrated=True)
        quotes, ok = pipeline.quotes_for(d, state["evidence"][d]["selected"] if d else None)
        abstained = s["abstain"] and conf < pipeline.rule()["abstain_threshold"]
        return {"verdict": verdict, "confidence": conf, "decisive_doc": d or "", "quotes": quotes if ok else [],
                "quotes_verbatim": ok, "abstained": abstained}

    cg = StateGraph(CheckState)
    for name, fn in [("retriever_agent", retriever_agent), ("evidence_agent", evidence_agent),
                     ("judge_agent", judge_agent), ("decision", decision)]:
        cg.add_node(name, fn)
    cg.add_edge(START, "retriever_agent"); cg.add_edge("retriever_agent", "evidence_agent")
    cg.add_edge("evidence_agent", "judge_agent"); cg.add_edge("judge_agent", "decision"); cg.add_edge("decision", END)
    claim_checker = cg.compile(name="claim_checker")

    # ---------- main graph nodes
    def draft(body: str, config: RunnableConfig, store: BaseStore) -> dict:
        prefs = user_prefs(config, store)
        return {"tool": "send_report", "to": prefs.get("report_to", "editor@factcheck.example"),
                "subject": "Fact-check report (SciFact claim checker)", "body": body}

    async def supervisor(state: CheckState, config: RunnableConfig, *, store: BaseStore) -> Command:
        if state.get("final"):                                   # 2nd visit: the writer has reported back
            if state.get("wants_email") and not state.get("email_status"):
                return Command(goto="approval", update={"report_draft": draft(state["final"], config, store)})
            return Command(goto=END)
        # 1st visit. Rules on the LATEST message only (a small model re-reading old turns asked for approval twice in the
        # course app; the decision that leads to a high-risk action must not depend on the history).
        text = last_user_message(state)
        claim, email_part = split_request(text)
        wants_email = bool(email_part)
        if wants_email and not claim:                            # "Email that report to the editor."
            if state.get("last_report"):
                return Command(goto="approval", update={"route": "email", "wants_email": True, "final": state["last_report"],
                                                        "report_draft": draft(state["last_report"], config, store)})
            msg = "There is no report to email yet: ask me to check a claim first."
            return Command(goto=END, update={"route": "email", "final": msg, "messages": [AIMessage(msg)]})
        route = "search" if SEARCH_RE.search(claim) else "check"
        cid = data.find_claim(claim) if route == "check" else None
        if cid:                                                  # a SciFact claim: use the dataset's exact wording
            claim = data.claims()[cid]["claim"]
        if route == "search":
            claim = re.sub(r"^\s*(find|search( for)?|show( me)?|list|look\s*up|get|give me)\s+((me\s+)?(the\s+)?(papers?|studies|"
                           r"articles?|abstracts?|publications?)\s+(about|on|for|regarding)\s+)?", "", claim, flags=re.I) or claim
        return Command(goto="search_agent" if route == "search" else "claim_checker",
                       update={"route": route, "wants_email": wants_email, "claim": claim})

    async def search_agent(state: CheckState, config: RunnableConfig):
        s = settings(config)
        return {"results": await run_search(state["claim"], s["retriever"], max(s["k"], 5))}

    async def writer(state: CheckState, config: RunnableConfig, *, store: BaseStore):
        prefs, s, docs = user_prefs(config, store), settings(config), data.docs(); extra = {}
        if state["route"] == "search":
            lines = [f"**Abstracts about:** {state['claim']}"]
            for i, h in enumerate(state["results"], 1):
                lines.append(f"{i}. {h['title']}  \n   `[{h['doc_id']}]` · score {h['score']}")
            answer = "\n".join(lines)
        else:
            gold = data.find_claim(state["claim"])
            head = (f"**NOT SURE** — confidence {state['confidence']:.2f} is below the abstain threshold "
                    f"({pipeline.rule()['abstain_threshold']:.2f}); best guess **{state['verdict']}**" if state["abstained"]
                    else f"**{state['verdict']}** — confidence {state['confidence']:.2f}")
            lines = [f"**Claim:** {state['claim']}", head]
            if gold:
                lines.append(f"_SciFact gold label for this claim: {data.claims()[gold]['label']}_")
            if state["decisive_doc"]:
                d = state["decisive_doc"]; lines.append(f"**Deciding abstract:** {docs[d]['title']} `[{d}]`")
                lines += [f"> \"{q}\"" for q in state["quotes"]]
            if s["explain"]:
                text, ok = await asyncio.to_thread(pipeline.explain, state["claim"],
                                                   "NOT SURE (low confidence)" if state["abstained"] else state["verdict"], state["quotes"])
                lines.append(text + ("" if ok else "  _[warning: a quote is not verbatim]_"))
                extra = {"explanation": text, "explanation_verbatim": ok}
            answer = "\n\n".join(lines)
        if prefs.get("sign_off"):
            answer += f"\n\n{prefs['sign_off']}"
        return {"final": answer, "last_report": answer, "messages": [AIMessage(answer)], **extra}

    async def approval(state: CheckState, config: RunnableConfig):
        """Human-in-the-loop. The graph is compiled with interrupt_before=["approval"]: it pauses BEFORE this node, the UI
        shows report_draft, and the human's decision arrives with the resume call (resume_after_approval).
        (A breakpoint instead of interrupt(): interrupt() needs Python 3.11+ inside async graphs; this works on 3.10.)"""
        d = state["report_draft"]; assert d["tool"] in RISKY_TOOLS
        decision_ = config.get("configurable", {}).get("approval_decision", "reject")      # no decision = nothing is sent
        if decision_ == "approve":
            await tools.send_report.ainvoke({k: d[k] for k in ("to", "subject", "body")})
            return {"email_status": "sent", "approval_decision": decision_}
        return {"email_status": "rejected", "approval_decision": decision_}

    g = StateGraph(CheckState)
    g.add_node("supervisor", supervisor, destinations=("claim_checker", "search_agent", "approval", END))
    g.add_node("claim_checker", claim_checker)
    g.add_node("search_agent", search_agent)
    g.add_node("writer", writer)
    g.add_node("approval", approval)
    g.add_edge(START, "supervisor")
    g.add_edge("claim_checker", "writer")
    g.add_edge("search_agent", "writer")
    g.add_edge("writer", "supervisor")
    g.add_edge("approval", END)
    graph = g.compile(checkpointer=checkpointer, store=store, interrupt_before=["approval"])
    graph.agents = {"claim_checker": claim_checker}           # kept for the UI's diagrams
    graph.tool_plan = {"search": "search_abstracts", "via": tools_via}
    return graph


def pending_approval(graph, cfg) -> dict:
    """The draft waiting for a human decision, or None when the graph is not paused at the approval step."""
    snap = graph.get_state(cfg)
    return snap.values.get("report_draft") if snap.next == ("approval",) else None


def approval_config(cfg, decision: str) -> dict:
    """The run config that resumes a paused graph with the human's decision ("approve" / "reject")."""
    return {**cfg, "configurable": {**cfg["configurable"], "approval_decision": decision}}


async def resume_after_approval(graph, cfg, decision: str):
    """Let the paused graph continue with the human's decision (what Command(resume=...) does with interrupt())."""
    return await graph.ainvoke(None, approval_config(cfg, decision))
