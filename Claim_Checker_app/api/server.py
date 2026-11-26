"""HTTP API for the website: the same multi-agent graph as the Streamlit app, streamed to the browser step by step.

    uvicorn api.server:app --port 8000          (run from the Claim_Checker_app folder; Colab: Colab_launch_api.ipynb)

Endpoints
    GET  /api/health                  model status, cache sizes, abstain threshold, settings options
    POST /api/warmup                  load the model in this process (called once by the Colab launcher)
    POST /api/check                   {text, thread_id, settings} -> Server-Sent Events, one per agent step:
                                        route · retrieval · evidence · judge · decision · explanation · search ·
                                        approval_required · email · final · error
    POST /api/approve                 {thread_id, decision: "approve"|"reject"} -> the same event stream (human-in-the-loop)
    GET  /api/abstract/{doc_id}       one abstract with its sentences
    GET  /api/outbox                  reports "sent" after a human approved them

Every event's data is JSON; the website builds one result object from them (the same shape as the pre-computed showcase
files made by scripts/app_build/export_showcase.py), so live and showcase results render identically.
"""
import json
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))      # the claimcheck package

from fastapi import FastAPI, HTTPException                             # noqa: E402
from fastapi.middleware.cors import CORSMiddleware                     # noqa: E402
from fastapi.responses import StreamingResponse                        # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver                  # noqa: E402
from langgraph.store.memory import InMemoryStore                       # noqa: E402
from pydantic import BaseModel, Field                                  # noqa: E402

from claimcheck import config, data, model, pipeline, tools            # noqa: E402
from claimcheck.graph import approval_config, build_system, new_turn, pending_approval   # noqa: E402

ENGINE = {}
OPTIONS = {"retriever": config.RETRIEVERS, "k": [1, 3, 5], "read": ["full", "selected"], "rule": ["learned", "v1"]}


@asynccontextmanager
async def lifespan(app):
    store = InMemoryStore()
    ENGINE["graph"] = await build_system("local", InMemorySaver(), store)
    ENGINE["store"] = store
    yield


app = FastAPI(title="SciFact Claim Checker API", version="1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("CLAIM_API_ORIGINS", "*").split(","),
                   allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["*"])


class Settings(BaseModel):
    retriever: str = config.RETRIEVER
    k: int = config.K
    read: str = "full"
    rule: str = "learned"
    explain: bool = True
    abstain: bool = True


class CheckRequest(BaseModel):
    text: str = Field(min_length=3, max_length=600)
    thread_id: str = Field(min_length=1, max_length=80)
    settings: Settings = Settings()
    report_to: str = "editor@factcheck.example"


class ApproveRequest(BaseModel):
    thread_id: str
    decision: str


def run_config(thread_id: str, s: Settings) -> dict:
    for key, allowed in OPTIONS.items():
        if getattr(s, key) not in allowed:
            raise HTTPException(422, f"{key} must be one of {allowed}")
    return {"configurable": {"thread_id": thread_id, "user_id": "web", **s.model_dump()}, "recursion_limit": config.RECURSION_LIMIT}


def gold_info(claim: str):
    cid = data.find_claim(claim)
    if not cid:
        return None
    c = data.claims()[cid]
    return {"claim_id": cid, "label": c["label"], "split": c["split"], "evidence_docs": c["evidence_docs"],
            "sentences": {d: sorted({i for s in g["sets"] for i in s}) for d, g in c["gold"].items()}}


def to_events(node: str, update: dict, state: dict) -> list:
    """Translate one LangGraph node update into website events (name, payload)."""
    docs, out = data.docs(), []
    if node == "supervisor" and "route" in update:
        state["claim"] = update.get("claim", "")
        out.append(("route", {"route": update["route"], "claim": update.get("claim", ""), "wants_email": update.get("wants_email", False),
                              "gold": gold_info(update.get("claim", "")) if update["route"] == "check" else None}))
    elif node == "retriever_agent":
        out.append(("retrieval", {"hits": [{"doc_id": d, "title": docs[d]["title"], "score": round(s, 4), "sentences": docs[d]["sents"]}
                                           for d, s in update.get("hits", [])]}))
    elif node == "evidence_agent":
        out.append(("evidence", {"evidence": update.get("evidence", {})}))
    elif node == "judge_agent":
        out.append(("judge", {"judge": {d: [round(float(p), 4) for p in pipeline.softmax(lp)] for d, lp in update.get("doc_lps", [])}}))
    elif node == "decision":
        out.append(("decision", {"verdict": update.get("verdict"), "confidence": round(update.get("confidence", 0.0), 4),
                                 "abstained": update.get("abstained", False), "threshold": round(pipeline.rule()["abstain_threshold"], 4),
                                 "decisive_doc": update.get("decisive_doc") or None, "quotes": update.get("quotes", []),
                                 "quotes_verbatim": update.get("quotes_verbatim", True)}))
    elif node == "search_agent":
        out.append(("search", {"results": update.get("results", [])}))
    elif node == "writer":
        if update.get("explanation"):
            out.append(("explanation", {"text": update["explanation"], "verbatim": update.get("explanation_verbatim", True)}))
        out.append(("final", {"markdown": update.get("final", "")}))
    elif node == "approval":
        out.append(("email", {"status": update.get("email_status")}))
    return out


def sse(name: str, payload: dict, t0: float) -> str:
    return f"event: {name}\ndata: {json.dumps({**payload, 't': round(time.time() - t0, 2)})}\n\n"


async def stream(graph_input, cfg):
    graph, t0, state = ENGINE["graph"], time.time(), {}
    try:
        async for namespace, chunk in graph.astream(graph_input, cfg, stream_mode="updates", subgraphs=True):
            for node, update in chunk.items():
                if node in ("__interrupt__", "claim_checker"):
                    continue
                for name, payload in to_events(node, update or {}, state):
                    yield sse(name, payload, t0)
        draft = pending_approval(graph, cfg)
        if draft:
            yield sse("approval_required", {"draft": draft}, t0)
        yield sse("done", {"model": model.status()}, t0)
    except Exception as e:                                      # shown in the website instead of a broken stream
        yield sse("error", {"message": f"{type(e).__name__}: {e}"}, t0)


@app.get("/api/health")
def health():
    r = pipeline.rule()
    return {"ok": True, "model": model.status(), "cached": {"judge": len(model.judge_scorer().cache),
            "evidence": len(model.evidence_scorer().cache)}, "threshold": r["abstain_threshold"], "temperature": r["temperature"],
            "options": OPTIONS, "defaults": Settings().model_dump()}


@app.post("/api/warmup")
async def warmup():
    """Load the model inside THIS server process (the launcher calls it once), so the first live claim is fast.
    Loading it anywhere else (e.g. in the notebook's own kernel) would put a second 8 GB copy on the GPU."""
    import asyncio
    await asyncio.to_thread(model.load_model)
    return {"ok": True, "model": model.status()}


@app.post("/api/check")
async def check(req: CheckRequest):
    cfg = run_config(req.thread_id, req.settings)
    ENGINE["store"].put(("users", "web"), "preferences", {"report_to": req.report_to, "sign_off": "— SciFact Claim Checker (P08)"})
    if pending_approval(ENGINE["graph"], cfg):
        raise HTTPException(409, "this conversation is waiting for an approve / reject decision")
    return StreamingResponse(stream(new_turn(req.text.strip()), cfg), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/approve")
async def approve(req: ApproveRequest):
    if req.decision not in ("approve", "reject"):
        raise HTTPException(422, "decision must be 'approve' or 'reject'")
    cfg = run_config(req.thread_id, Settings())
    if not pending_approval(ENGINE["graph"], cfg):
        raise HTTPException(409, "nothing is waiting for approval in this conversation")
    return StreamingResponse(stream(None, approval_config(cfg, req.decision)), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/abstract/{doc_id}")
def abstract(doc_id: str):
    d = data.docs().get(doc_id)
    if d is None:
        raise HTTPException(404, "no such abstract")
    return {"doc_id": doc_id, "title": d["title"], "sentences": d["sents"]}


@app.get("/api/outbox")
def outbox():
    return {"outbox": tools.OUTBOX[::-1]}
