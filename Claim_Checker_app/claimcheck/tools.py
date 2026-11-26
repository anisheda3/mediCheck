"""Local agent tools: plain Python functions the agents call in-process.

| Tool             | Type                         | Risk | Policy                      |
|------------------|------------------------------|------|-----------------------------|
| search_abstracts | Retrieval — SciFact corpus   | Low  | runs automatically          |
| read_abstract    | Retrieval — one abstract     | Low  | runs automatically          |
| send_report      | Action — emails a fact-check | HIGH | human approval (interrupt)  |

The MCP server (mcp_server/scifact_server.py) exposes the same retrieval tools under the same names, so the agents can use
either source without any other change.
"""
import json
from datetime import datetime

from langchain_core.tools import tool

from . import config, data, retrieval


@tool
def search_abstracts(query: str, retriever: str = "dense", k: int = 3) -> str:
    """Search the 5,183 SciFact research abstracts for the ones most relevant to a claim or topic.
    retriever: one of dense, dense+rr, hybrid, hybrid+rr, bm25, bm25+rr. Returns JSON: [{doc_id, title, score}]."""
    if retriever not in config.RETRIEVERS:
        return json.dumps({"error": f"unknown retriever {retriever!r}; use one of {config.RETRIEVERS}"})
    return json.dumps(retrieval.search(query, retriever, int(k)))


@tool
def read_abstract(doc_id: str) -> str:
    """Return one SciFact abstract: its title and its numbered sentences."""
    d = data.docs().get(str(doc_id))
    if d is None:
        return f"No abstract with id {doc_id}."
    return d["title"] + "\n" + "\n".join(f"[{i}] {s}" for i, s in enumerate(d["sents"]))


OUTBOX = []          # stands in for a real mail server; the UI shows it on the "Outbox" tab


@tool
def send_report(to: str, subject: str, body: str) -> str:
    """Email a fact-check report. HIGH RISK: cannot be undone. Only call after a human has approved it."""
    OUTBOX.append({"time": datetime.now().strftime("%H:%M:%S"), "to": to, "subject": subject, "body": body})
    return f"Email sent to {to}."
