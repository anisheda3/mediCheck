"""The website API end to end (FastAPI TestClient, real agent graph, cached scores; no PyTorch needed — tests/torchfree.py):
event stream of a check, the result matching the Colab run, search, human-in-the-loop approve / reject, errors.
    python tests/test_api.py"""
import json
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "tests"))
sys.stdout.reconfigure(encoding="utf-8")
import torchfree                               # noqa: E402

torchfree.install()
from fastapi.testclient import TestClient      # noqa: E402

from api.server import app                     # noqa: E402
from claimcheck import config                  # noqa: E402

log = {r["claim_id"]: r for r in map(json.loads, open(config.ARTEFACTS_DIR / "v2" / "logs" / "final_system.jsonl", encoding="utf-8"))}
NO_EXPLAIN = {"explain": False}


def events(resp):
    out, name = [], None
    for line in resp.iter_lines():
        if line.startswith("event: "): name = line[7:]
        elif line.startswith("data: "): out.append((name, json.loads(line[6:])))
    return out


with TestClient(app) as client:
    h = client.get("/api/health").json(); assert h["ok"] and h["cached"]["judge"] > 4000, h
    print(f"1. health: model '{h['model']}', {h['cached']['judge']:,} cached judge scores, threshold {h['threshold']:.3f}")

    with client.stream("POST", "/api/check", json={"text": "Dexamethasone decreases risk of postoperative bleeding.",
                                                   "thread_id": "t1", "settings": NO_EXPLAIN}) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        ev = events(r)
    names = [n for n, _ in ev]; d = dict(ev)
    assert names == ["route", "retrieval", "evidence", "judge", "decision", "final", "done"], names
    assert d["route"]["gold"]["label"] == "CONTRADICT" and [h["doc_id"] for h in d["retrieval"]["hits"]] == log["338"]["hits"]
    assert d["decision"]["verdict"] == "CONTRADICT" and d["decision"]["decisive_doc"] == "23349986" and len(d["retrieval"]["hits"][0]["sentences"]) > 3
    print(f"2. check streams {names}; CONTRADICT {d['decision']['confidence']:.2f}, deciding abstract 23349986, gold attached")

    with client.stream("POST", "/api/check", json={"text": "Find papers about pioglitazone and cancer risk", "thread_id": "t2"}) as r:
        ev = dict(events(r))
    assert ev["route"]["route"] == "search" and len(ev["search"]["results"]) == 5
    print("3. search route: 5 abstracts")

    with client.stream("POST", "/api/check", json={"text": "Hypoglycemia increases the risk of dementia. Email the report to the editor.",
                                                   "thread_id": "t3", "settings": NO_EXPLAIN, "report_to": "prof@x.example"}) as r:
        ev = dict(events(r))
    assert ev["decision"]["verdict"] == "SUPPORT" and ev["approval_required"]["draft"]["to"] == "prof@x.example"
    assert client.post("/api/check", json={"text": "Another claim.", "thread_id": "t3"}).status_code == 409
    with client.stream("POST", "/api/approve", json={"thread_id": "t3", "decision": "approve"}) as r:
        ev2 = dict(events(r))
    assert ev2["email"]["status"] == "sent" and client.get("/api/outbox").json()["outbox"][0]["to"] == "prof@x.example"
    print("4. claim + email: approval_required → (new question refused while paused) → approve → sent, in the outbox")

    with client.stream("POST", "/api/check", json={"text": "Email that report to the editor.", "thread_id": "t3"}) as r:
        ev = dict(events(r))
    assert "approval_required" in ev and ev["route"]["route"] == "email"
    with client.stream("POST", "/api/approve", json={"thread_id": "t3", "decision": "reject"}) as r:
        assert dict(events(r))["email"]["status"] == "rejected"
    print("5. follow-up 'Email that report' (memory) → approval → reject")

    assert client.post("/api/check", json={"text": "x y z", "thread_id": "t4", "settings": {"k": 7}}).status_code == 422
    assert client.post("/api/approve", json={"thread_id": "nope", "decision": "approve"}).status_code == 409
    with client.stream("POST", "/api/check", json={"text": "A claim nobody has checked before about zebras.", "thread_id": "t5"}) as r:
        ev = dict(events(r))
    assert "error" in ev and "cache miss" not in ev.get("route", {}), ev.keys()
    print(f"6. bad settings → 422; approve without a pause → 409; an uncached claim here → error event ({ev['error']['message'][:60]}…)")
    assert client.get("/api/abstract/23349986").json()["title"].startswith("Dexamethasone")
print("API tests passed")
