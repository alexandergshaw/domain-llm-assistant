"""
BM25-style keyword retrieval over local .txt files in backend/knowledge_base/.

Scoring uses term frequency (TF) weighted by inverse document frequency (IDF)
without external dependencies beyond the standard library.
"""

import math
import os
import re
from pathlib import Path
from typing import List, Tuple

KNOWLEDGE_BASE_DIR = Path(__file__).parent.parent / "knowledge_base"


def _tokenize(text: str) -> List[str]:
    """Lowercase and split on non-alphanumeric characters."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _load_documents() -> List[Tuple[str, List[str]]]:
    """Return list of (filename, tokens) for every .txt file in knowledge_base/."""
    docs: List[Tuple[str, List[str]]] = []
    if not KNOWLEDGE_BASE_DIR.exists():
        return docs
    for path in sorted(KNOWLEDGE_BASE_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        docs.append((path.name, _tokenize(text)))
    return docs


def _build_idf(docs: List[Tuple[str, List[str]]]) -> dict:
    """Compute IDF scores for every term across all documents."""
    n = len(docs)
    if n == 0:
        return {}
    df: dict = {}
    for _, tokens in docs:
        for term in set(tokens):
            df[term] = df.get(term, 0) + 1
    return {term: math.log((n + 1) / (freq + 1)) + 1.0 for term, freq in df.items()}


def retrieve(query: str, top_k: int = 3) -> List[str]:
    """
    Return up to *top_k* relevant passages (full file contents) ranked by BM25-style score.

    Parameters
    ----------
    query:
        The user query string.
    top_k:
        Maximum number of documents to return.
    """
    docs = _load_documents()
    if not docs:
        return []

    idf = _build_idf(docs)
    query_terms = _tokenize(query)

    # BM25 hyperparameters
    k1 = 1.5
    b = 0.75
    avg_dl = sum(len(tokens) for _, tokens in docs) / len(docs)

    scored: List[Tuple[float, str]] = []
    for filename, tokens in docs:
        dl = len(tokens)
        tf_map: dict = {}
        for t in tokens:
            tf_map[t] = tf_map.get(t, 0) + 1

        score = 0.0
        for term in query_terms:
            if term not in idf:
                continue
            tf = tf_map.get(term, 0)
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * dl / avg_dl)
            score += idf[term] * (numerator / denominator)

        if score > 0:
            # Read the original file text to return as context
            doc_path = KNOWLEDGE_BASE_DIR / filename
            text = doc_path.read_text(encoding="utf-8", errors="ignore").strip()
            scored.append((score, text))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [text for _, text in scored[:top_k]]
