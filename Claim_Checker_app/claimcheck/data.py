"""The SciFact data the system works on, as exported from the final notebook (scripts/analysis/x5_export_app_data.py):
5,183 abstracts with the original sentence splits (the prompts and the cached scores depend on them), 1,109 labelled claims,
the frozen 300-claim test set, and the settings chosen on CV."""
import json
import re
from functools import lru_cache

from . import config


def norm(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


@lru_cache(maxsize=1)
def docs() -> dict:
    """doc_id -> {"title", "text", "sents", "src"}, in corpus order."""
    return json.load(open(config.DATA_DIR / "scifact_docs.json", encoding="utf-8"))


@lru_cache(maxsize=1)
def claims() -> dict:
    """claim_id -> {"claim", "label", "split" (cv / test), "gold_docs", "evidence_docs", "gold": {doc: {label, sets}}}."""
    return json.load(open(config.DATA_DIR / "scifact_claims.json", encoding="utf-8"))


@lru_cache(maxsize=1)
def meta() -> dict:
    return json.load(open(config.DATA_DIR / "pipeline_meta.json", encoding="utf-8"))


def _key(text: str) -> str:
    return norm(text).lower().rstrip(" .!?")


@lru_cache(maxsize=1)
def _by_text() -> dict:
    return {_key(c["claim"]): cid for cid, c in claims().items()}


def find_claim(text: str):
    """The SciFact claim with this text (ignoring spacing, case and a final full stop), or None."""
    return _by_text().get(_key(text))


def test_ids() -> list:
    return meta()["test_ids"]


def doc_text(doc_id: str) -> str:
    d = docs()[doc_id]
    return (d["title"] + ". " + d["text"]).strip()
