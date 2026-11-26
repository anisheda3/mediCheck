"""Test harness for machines where PyTorch cannot load (e.g. Windows Smart App Control blocking torch's DLLs).

* chat(): renders Qwen3's chat template with Jinja exactly as transformers' apply_chat_template does, so prompts (and the
  cache keys built from them) are identical without importing transformers/torch. Verified by cache hits on the notebook's
  own caches (see __main__).
* logged_retrieval(): the retriever answers from the Colab run's logged top-k for the 300 test claims (no embedding model).
Only for tests: the app itself uses the real tokenizer and retriever.
"""
import json
from functools import lru_cache
from pathlib import Path

from huggingface_hub import hf_hub_download
from jinja2.sandbox import ImmutableSandboxedEnvironment

from claimcheck import config, data, model, retrieval


@lru_cache(maxsize=1)
def _template():
    cfg = json.load(open(hf_hub_download(config.LLM_NAME, "tokenizer_config.json"), encoding="utf-8"))
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False, separators=None, sort_keys=False: json.dumps(
        x, indent=indent, ensure_ascii=ensure_ascii, separators=separators, sort_keys=sort_keys)
    def raise_exception(msg): raise ValueError(msg)
    env.globals["raise_exception"] = raise_exception
    return env.from_string(cfg["chat_template"]), cfg


def chat(system: str, user: str) -> str:
    tpl, cfg = _template()
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return tpl.render(messages=msgs, add_generation_prompt=True, enable_thinking=False,
                      bos_token=cfg.get("bos_token") or "", eos_token=cfg.get("eos_token") or "")


@lru_cache(maxsize=1)
def _logged():
    f = config.ARTEFACTS_DIR / "v2" / "logs" / "final_system.jsonl"
    out = {}
    for r in map(json.loads, open(f, encoding="utf-8")):
        hits = next(t["hits"] for t in r["trace"] if t["agent"] == "retriever")
        out[data.claims()[r["claim_id"]]["claim"]] = [(d, float(s)) for d, s in hits]
    return out


class LoggedRetriever:
    """Dense top-k from the Colab log for the 300 test claims; BM25 (no PyTorch needed) for anything else."""
    def __init__(self):
        self.bm25 = retrieval.Retriever()           # BM25 + the saved embeddings; the query embedder is never loaded

    def retrieve(self, claim, method="dense", k=3):
        if method == "dense" and claim in _logged():
            return _logged()[claim][:k]
        return self.bm25.bm25_search(claim, k)


@lru_cache(maxsize=1)
def _retriever():
    return LoggedRetriever()


def install():
    """Patch the engine: Jinja chat template, logged retrieval, and no model loading (a cache miss raises)."""
    model.chat = chat
    retrieval.get_index = _retriever
    model.load_model = lambda: (_ for _ in ()).throw(RuntimeError("cache miss: the model would have to run"))


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    install()
    from claimcheck import pipeline
    ids = data.test_ids(); js, es = model.judge_scorer(), model.evidence_scorer(); n = 0
    for c in ids:
        claim = data.claims()[c]["claim"]; hits = [d for d, _ in retrieval.get_index().retrieve(claim)]
        for d in hits:
            doc = data.docs()[d]
            n += js.key(pipeline.judge_prompt(claim, doc["title"], doc["sents"]), config.LABELS) in js.cache
    print(f"Jinja-rendered judge prompts found in the notebook's cache: {n}/{3 * len(ids)}")
