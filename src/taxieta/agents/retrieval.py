"""Small retrieval index over docs/, runbooks and model cards for the ops copilot.

Embeddings: Hugging Face sentence-transformers when installed (pip install sentence-transformers),
otherwise a TF-IDF index from scikit-learn. Same interface either way, so CI does not need torch.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from taxieta.config import get_settings

log = logging.getLogger(__name__)
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def chunk_markdown(text: str, source: str, max_chars: int = 1200) -> list[dict]:
    """Split on headings, then cap length. Keeps each chunk about one topic."""
    chunks: list[dict] = []
    heading = ""
    for block in re.split(r"\n(?=#{1,3} )", text):
        first = block.splitlines()[0] if block else ""
        if first.startswith("#"):
            heading = first.lstrip("# ").strip()
        for i in range(0, len(block), max_chars):
            piece = block[i : i + max_chars].strip()
            if piece:
                chunks.append({"source": source, "heading": heading, "text": piece})
    return chunks


class DocIndex:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        texts = [c["text"] for c in chunks]
        try:
            from sentence_transformers import SentenceTransformer

            self._st = SentenceTransformer(EMBED_MODEL)
            self.matrix = self._st.encode(texts, normalize_embeddings=True)
            self.kind = "sentence-transformers"
        except ImportError:
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
            self.matrix = self._tfidf.fit_transform(texts)
            self.kind = "tfidf"

    def _embed(self, query: str):
        if self.kind == "sentence-transformers":
            return self._st.encode([query], normalize_embeddings=True)
        return self._tfidf.transform([query])

    def search(self, query: str, k: int = 4) -> list[dict]:
        if not self.chunks:
            return []
        q = self._embed(query)
        sim = self.matrix @ q.T
        scores = sim.toarray().ravel() if hasattr(sim, "toarray") else np.asarray(sim).ravel()
        top = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": round(float(scores[i]), 3)} for i in top if scores[i] > 0]


@lru_cache
def get_index(root: str | None = None) -> DocIndex:
    base = Path(root) if root else get_settings().docs_dir
    chunks: list[dict] = []
    for p in sorted(base.rglob("*.md")):
        chunks += chunk_markdown(p.read_text(encoding="utf-8"), str(p.relative_to(base.parent)))
    log.info("indexed %d chunks from %s", len(chunks), base)
    return DocIndex(chunks)
