"""The retriever agent's tool — the notebook's §5a retrieval stack (Module 3 RAG lab: BM25, dense, RRF, cross-encoder).

    claim -> BM25 (keywords) and dense (bge-small, inner product over the 5,183 abstract embeddings), top 100 each
          -> hybrid = Reciprocal Rank Fusion of the two lists
          -> optional "+rr": the cross-encoder re-ranks the top 20
          -> the pipeline keeps the top k (k = 3, chosen on CV; the final system uses plain dense)

The abstract embeddings are the notebook's own (`artefacts/bge_corpus.npy`), so retrieval matches the Colab run. Dense search
is an exact inner product in NumPy (what faiss.IndexFlatIP computes), which also avoids faiss's DLL on locked-down Windows PCs.
"""
import json
import re
import threading
from functools import lru_cache

import numpy as np

from . import config, data

STOP = set("a an and are as at be by for from has have in into is it its of on or that the their to was were which with".split())
_lock = threading.Lock()


def tokenize(text: str) -> list:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


@lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL, device="cpu")       # the GPU is left to the 4B model


@lru_cache(maxsize=1)
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(config.RERANK_MODEL, device="cpu", max_length=512)


class Retriever:
    def __init__(self):
        from rank_bm25 import BM25Okapi
        self.doc_ids = list(data.docs())
        ids_file, emb_file = config.ARTEFACTS_DIR / "bge_corpus_ids.json", config.ARTEFACTS_DIR / "bge_corpus.npy"
        if emb_file.exists() and json.load(open(ids_file, encoding="utf-8")) == self.doc_ids:
            self.E = np.load(emb_file).astype("float32")
        else:                                   # no notebook artefacts: embed the corpus once (a few minutes on CPU)
            self.E = embedder().encode([data.doc_text(d) for d in self.doc_ids], batch_size=64,
                                       normalize_embeddings=True).astype("float32")
        self.bm25 = BM25Okapi([tokenize(data.doc_text(d)) for d in self.doc_ids])
        self._first, self._rr = {}, {}

    def bm25_search(self, query: str, k: int) -> list:
        scores = self.bm25.get_scores(tokenize(query)); top = np.argsort(scores)[::-1][:k]
        return [(self.doc_ids[i], float(scores[i])) for i in top]

    def dense_search(self, query: str, k: int) -> list:
        q = embedder().encode([config.BGE_QUERY_INSTRUCTION + query], normalize_embeddings=True).astype("float32")
        s = (q @ self.E.T)[0]; top = np.argsort(-s, kind="stable")[:k]
        return [(self.doc_ids[i], float(s[i])) for i in top]

    @staticmethod
    def rrf_fuse(dense_hits, bm25_hits, k_const=config.RRF_K, top_k=3):
        """Reciprocal Rank Fusion: combine two ranked lists by rank position, not raw score."""
        scores = {}
        for hits in (dense_hits, bm25_hits):
            for rank, (doc_id, _) in enumerate(hits): scores[doc_id] = scores.get(doc_id, 0) + 1 / (k_const + rank + 1)
        return sorted(scores.items(), key=lambda x: -x[1])[:top_k]

    def first_stage(self, claim: str) -> dict:
        if claim not in self._first:
            D = config.FIRST_STAGE_DEPTH; bm, de = self.bm25_search(claim, D), self.dense_search(claim, D)
            self._first[claim] = {"bm25": bm, "dense": de, "hybrid": self.rrf_fuse(de, bm, config.RRF_K, D)}
        return self._first[claim]

    def rerank(self, query: str, candidates: list) -> list:
        scores = reranker().predict([[query, data.doc_text(d)] for d, _ in candidates], batch_size=32, show_progress_bar=False)
        order = np.argsort(scores)[::-1]
        return [(candidates[i][0], float(scores[i])) for i in order]

    def retrieve(self, claim: str, method: str = config.RETRIEVER, k: int = config.K) -> list:
        """Top-k (doc_id, score). method in config.RETRIEVERS; '+rr' re-ranks the top 20 first-stage candidates."""
        base = method.replace("+rr", "")
        if not method.endswith("+rr"): return self.first_stage(claim)[base][:k]
        if (claim, base) not in self._rr:
            self._rr[(claim, base)] = self.rerank(claim, self.first_stage(claim)[base][: config.RERANK_DEPTH])
        return self._rr[(claim, base)][:k]


@lru_cache(maxsize=1)
def _index():
    return Retriever()


def get_index() -> Retriever:
    with _lock:
        return _index()


def search(query: str, method: str = config.RETRIEVER, k: int = config.K) -> list:
    """[{doc_id, title, score}] — what the search tools return (locally and over MCP)."""
    docs = data.docs()
    return [{"doc_id": d, "title": docs[d]["title"], "score": round(s, 4)} for d, s in get_index().retrieve(query, method, k)]
