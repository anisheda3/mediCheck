"""SciFact retrieval MCP server.

Exposes the retrieval side of the claim checker from a separate process that ANY MCP client (this app, Claude Desktop, an
IDE, the MCP Inspector, ...) can discover and call. The language model stays in the app: the server only searches and reads.

Tools     : search_abstracts (dense / BM25 / hybrid, optional cross-encoder re-rank), read_abstract, list_retrievers
Resources : abstract://{doc_id}  (one abstract),  claims://test  (the 300 frozen test claims with their gold labels)

Run it:
    python mcp_server/scifact_server.py                     # streamable HTTP on 127.0.0.1:8766/mcp (used by the app)
    python mcp_server/scifact_server.py --transport stdio   # for Claude Desktop / MCP Inspector
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))     # so we can import the claimcheck package

from mcp.server.fastmcp import FastMCP                               # noqa: E402

from claimcheck import config, data, retrieval                       # noqa: E402

mcp = FastMCP("scifact-retrieval", host=config.MCP_HOST, port=config.MCP_PORT)


@mcp.tool()
def search_abstracts(query: str, retriever: str = "dense", k: int = 3) -> str:
    """Search the 5,183 SciFact research abstracts for the ones most relevant to a claim or topic.
    retriever: one of dense, dense+rr, hybrid, hybrid+rr, bm25, bm25+rr. Returns JSON: [{doc_id, title, score}]."""
    if retriever not in config.RETRIEVERS:
        return json.dumps({"error": f"unknown retriever {retriever!r}; use one of {config.RETRIEVERS}"})
    return json.dumps(retrieval.search(query, retriever, int(k)))


@mcp.tool()
def read_abstract(doc_id: str) -> str:
    """Return one SciFact abstract: its title and its numbered sentences."""
    d = data.docs().get(str(doc_id))
    if d is None:
        return f"No abstract with id {doc_id}."
    return d["title"] + "\n" + "\n".join(f"[{i}] {s}" for i, s in enumerate(d["sents"]))


@mcp.tool()
def list_retrievers() -> str:
    """The retrieval configurations the server supports (the final system uses 'dense', k = 3)."""
    return json.dumps(config.RETRIEVERS)


@mcp.resource("abstract://{doc_id}")
def abstract_resource(doc_id: str) -> str:
    """One SciFact abstract, e.g. abstract://23349986"""
    d = data.docs().get(str(doc_id))
    return f"{d['title']}\n\n{d['text']}" if d else f"No abstract with id {doc_id}."


@mcp.resource("claims://test")
def test_claims() -> str:
    """The 300 frozen test claims (SciFact dev split) with their gold labels."""
    c = data.claims()
    return json.dumps([{"id": i, "claim": c[i]["claim"], "label": c[i]["label"]} for i in data.test_ids()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", choices=["http", "stdio"], default="http")
    args = parser.parse_args()
    if args.transport == "http":
        retrieval.get_index().first_stage("warm-up")    # build the index and load the models once, before the first request
        print(f"SciFact MCP server listening on {config.MCP_URL}", file=sys.stderr, flush=True)
    mcp.run(transport="streamable-http" if args.transport == "http" else "stdio")
