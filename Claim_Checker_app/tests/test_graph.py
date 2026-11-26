"""End-to-end test of the agent graph without the UI and without running the 4B model (cached test claims, explanation off):
routing, the claim-checker subgraph, the search agent, short-term memory ("email that report"), long-term memory (sign-off),
human-in-the-loop approve / reject, and the same answers with tools from the MCP server.   python tests/test_graph.py [--mcp]"""
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")
from langgraph.checkpoint.memory import InMemorySaver     # noqa: E402
from langgraph.store.memory import InMemoryStore          # noqa: E402

from claimcheck import config, data, model, tools          # noqa: E402
from claimcheck.graph import build_system, new_turn, pending_approval, resume_after_approval   # noqa: E402

model.load_model = lambda: (_ for _ in ()).throw(RuntimeError("cache miss: the model would have to run"))
log = {r["claim_id"]: r for r in map(json.loads, open(config.ARTEFACTS_DIR / "v2" / "logs" / "final_system.jsonl", encoding="utf-8"))}


async def main(via):
    store = InMemoryStore(); store.put(("users", "t"), "preferences", {"report_to": "editor@x.example", "sign_off": "— P08 test"})
    g = await build_system(via, InMemorySaver(), store)
    cfg = lambda tid, **kw: {"configurable": {"thread_id": tid, "user_id": "t", "explain": False, **kw}}
    # 1. ten cached test claims: verdicts equal the Colab run (abstention off, so the verdict itself is compared)
    ids = data.test_ids()[:10]
    for c in ids:
        out = await g.ainvoke(new_turn(data.claims()[c]["claim"]), cfg(f"v-{c}", abstain=False))
        assert out["route"] == "check" and out["verdict"] == log[c]["verdict"], (c, out["verdict"], log[c]["verdict"])
        assert [d for d, _ in out["hits"]] == log[c]["hits"] and out["final"].endswith("— P08 test")
    print(f"[{via}] 1. ten cached test claims: same verdicts and abstracts as the Colab run; sign-off from the store")
    # 2. search route
    out = await g.ainvoke(new_turn("Find papers about pioglitazone and cancer risk"), cfg("s"))
    assert out["route"] == "search" and len(out["results"]) == 5 and out["claim"] == "pioglitazone and cancer risk", out["claim"]
    print(f"[{via}] 2. search route: 5 abstracts, query = {out['claim']!r}; top: {out['results'][0]['title'][:70]}")
    # 3. claim + email in one message -> interrupt -> approve
    claim = "Dexamethasone decreases risk of postoperative bleeding."
    out = await g.ainvoke(new_turn(claim + " Email the report to the editor."), cfg("e"))
    assert pending_approval(g, cfg("e"))["to"] == "editor@x.example" and out["claim"] == claim and out["wants_email"]
    out = await resume_after_approval(g, cfg("e"), "approve"); assert out["email_status"] == "sent" and tools.OUTBOX[-1]["to"] == "editor@x.example"
    print(f"[{via}] 3. claim + email: paused at approval, approved, sent to {tools.OUTBOX[-1]['to']}; verdict {out['verdict']}")
    # 4. short-term memory: a follow-up that only says "email that" reuses the previous report; reject sends nothing
    n = len(tools.OUTBOX)
    await g.ainvoke(new_turn(data.claims()[ids[0]]["claim"]), cfg("m"))
    out = await g.ainvoke(new_turn("Email that report to the editor."), cfg("m"))
    assert pending_approval(g, cfg("m")) and out["route"] == "email" and out["final"]
    out = await resume_after_approval(g, cfg("m"), "reject"); assert out["email_status"] == "rejected" and len(tools.OUTBOX) == n
    print(f"[{via}] 4. follow-up 'email that report' reused the previous answer from the checkpointer; rejected, nothing sent")
    # 5. the next question after an email turn does not ask for approval again
    out = await g.ainvoke(new_turn(data.claims()[ids[1]]["claim"]), cfg("m"))
    assert g.get_state(cfg("m")).next == () and not out["wants_email"]
    print(f"[{via}] 5. next question after the email turn: no approval requested")
    # 6. switches: k = 5, the v1 rule, the judge reading selected sentences (all cached for test claims)
    c = ids[2]; out = await g.ainvoke(new_turn(data.claims()[c]["claim"]), cfg("x", k=5))                    # ablation A2
    assert len(out["hits"]) == 5
    out2 = await g.ainvoke(new_turn(data.claims()[c]["claim"]), cfg("y", rule="v1", read="selected"))       # A1 + A5
    print(f"[{via}] 6. ablation switches ran from the caches: k=5 -> {out['verdict']}; v1 rule + selected sentences -> {out2['verdict']}")


asyncio.run(main("mcp" if "--mcp" in sys.argv else "local"))
print("graph tests passed")
