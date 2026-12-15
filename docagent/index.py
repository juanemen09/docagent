"""The document index behind the MCP tools: FAISS (dense) + BM25 (lexical), RRF, reranking.

Chunks, the Spanish word-vector embedder and BM25 come from rag-eval-es (`rageval`), so both
projects search the same corpus the same way; this module adds a FAISS inner-product index over
the normalized embeddings and the lookups the agent needs (read a section, list pages).
"""
import json
import re
from functools import lru_cache

import faiss
import numpy as np
from rageval.chunking import STRATEGIES, load_docs
from rageval.pipeline import CORPUS, ROOT as RAG_ROOT
from rageval.rerank import Reranker
from rageval.retrievers import BM25, Dense
from rageval.text import terms


class DocIndex:
    def __init__(self, chunking: str = "heading", k_rrf: int = 60, weights=(1.8, 0.2),
                 candidates: int = 30):
        # fusion and reranker weights default to what `rageval eval` fitted on its dev split
        self.chunks = STRATEGIES[chunking](load_docs(CORPUS))
        self.by_id = {c.id: i for i, c in enumerate(self.chunks)}
        self.bm25 = BM25(self.chunks)
        self.embedder = Dense(self.chunks)
        vecs = np.ascontiguousarray(self.embedder.mat.astype("float32"))
        self.faiss = faiss.IndexFlatIP(vecs.shape[1])   # cosine: vectors are L2-normalized
        self.faiss.add(vecs)
        self.reranker = Reranker(self.chunks, self.bm25, self.embedder)
        self.k_rrf, self.weights, self.candidates = k_rrf, weights, candidates
        tuned = RAG_ROOT / "pipeline" / "tuned.json"
        if tuned.exists():
            t = json.loads(tuned.read_text(encoding="utf-8"))
            self.weights = t["fusion"]["weights"]
            self.reranker.weights = t["reranker"]["weights"]
        self.df = {}
        for c in self.chunks:
            for t in set(terms(f"{c.header}\n{c.text}")):
                self.df[t] = self.df.get(t, 0) + 1

    def dense_search(self, query: str, k: int):
        q = self.embedder.embed(query).astype("float32")[None, :]
        scores, ids = self.faiss.search(q, k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

    def search(self, query: str, k: int = 5, depth: int = 50) -> list[dict]:
        """BM25 + FAISS fused with weighted RRF, then the top candidates reranked."""
        fused: dict[int, float] = {}
        for w, hits in zip(self.weights, (self.bm25.search(query, depth), self.dense_search(query, depth))):
            for rank, (i, _) in enumerate(hits):
                fused[i] = fused.get(i, 0.0) + w / (self.k_rrf + rank + 1)
        first = [i for i, _ in sorted(fused.items(), key=lambda x: -x[1])[: self.candidates]]
        out = []
        for i, score, _ in self.reranker.rerank(query, first, k):
            c = self.chunks[i]
            out.append({"id": c.id, "page": c.doc, "section": c.header, "score": round(score, 5),
                        "coverage": round(self.reranker.idf_coverage(query, i), 3),
                        "snippet": c.text[:300]})
        return out

    def read(self, chunk_id: str) -> dict | None:
        i = self.by_id.get(chunk_id)
        if i is None:
            return None
        c = self.chunks[i]
        return {"id": c.id, "page": c.doc, "section": c.header, "text": c.text}

    def pages(self, prefix: str = "") -> list[str]:
        return sorted({c.doc for c in self.chunks if c.doc.startswith(prefix)})

    def unknown_terms(self, query: str) -> list[str]:
        """Query terms that appear nowhere in the docs (e.g. 'kafka')."""
        return [t for t in dict.fromkeys(terms(query)) if t not in self.df]


    def unknown_names(self, query: str) -> list[str]:
        """Names in the question (capitalized mid-sentence, or hyphenated) that the docs never
        mention, e.g. 'Kafka', 'scikit-learn'. A strong sign the docs can't answer it."""
        out = []
        for n, tok in enumerate(re.findall(r"[\w][\w-]*", query)):
            if (n > 0 and tok[0].isupper()) or "-" in tok:
                ts = terms(tok)
                if ts and all(t not in self.df for t in ts):
                    out.append(tok)
        return out


@lru_cache(maxsize=1)
def get_index() -> DocIndex:
    return DocIndex()
