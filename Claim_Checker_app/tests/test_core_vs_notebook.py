"""The app's core must give the final notebook's answers. On the 300 frozen test claims, compare the app's retrieval, judge
scores, decision, confidence and quotes with the Colab run's logged trace (P08_4B/artefacts/v2/logs/final_system.jsonl).
Model loading is blocked: everything has to come from the notebook's caches.   python tests/test_core_vs_notebook.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")
from claimcheck import config, data, model, pipeline, retrieval      # noqa: E402

model.load_model = lambda: (_ for _ in ()).throw(RuntimeError("cache miss: the model would have to run"))
LOG = config.ARTEFACTS_DIR / "v2" / "logs" / "final_system.jsonl"
log = {r["claim_id"]: r for r in map(json.loads, open(LOG, encoding="utf-8"))}
ids = data.test_ids(); assert len(ids) == 300
n = dict(hits=0, lps=0, verdict=0, conf=0, quotes=0, decisive=0); misses = []
for c in ids:
    claim, r = data.claims()[c]["claim"], log[c]
    hits = [d for d, _ in retrieval.get_index().retrieve(claim, "dense", 3)]; n["hits"] += hits == r["hits"]
    try:
        lps = [[d, pipeline.judge_lp(claim, d)] for d in hits]
        sc = pipeline.sentence_scores(claim, hits)
    except RuntimeError:
        misses.append(c); continue
    n["lps"] += all(np.allclose(a[1], b[1]) for a, b in zip(lps, r["doc_lps"]))
    v, conf, dd, _ = pipeline.decide(lps, "learned", calibrated=False)
    n["verdict"] += v == r["verdict"]; n["conf"] += abs(conf - r["confidence"]) < 1e-9; n["decisive"] += dd == r["decisive_doc"]
    sel = {d: pipeline.select(sc[d]) for d in hits}
    n["quotes"] += all(sel[d] == r["evidence"][d]["selected"] for d in hits)
print({k: f"{v}/300" for k, v in n.items()}, "| claims needing the model:", len(misses), misses[:10])
assert not misses and all(v == 300 for v in n.values())
print("app core == final notebook on all 300 test claims (retrieval, evidence, judge, decision, confidence, quotes)")
