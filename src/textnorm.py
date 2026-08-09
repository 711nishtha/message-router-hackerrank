"""Text normalisation and a dependency-free deterministic TF-IDF similarity.

Kept free of scikit-learn on purpose: the only use is ranking at most a few
dozen short history strings per user, and a pure-Python implementation keeps
the submission reproducible with a much smaller dependency surface.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Iterable, Sequence

_WORD = re.compile(r"[a-z0-9]+")


def normalize(text: str) -> str:
    """Lowercase, strip accents, collapse whitespace and literal '\\n' escapes.

    The dataset stores newlines inside business templates as the two characters
    backslash-n, so those are flattened here before any lexicon matching.
    """
    if not text:
        return ""
    text = text.replace("\\n", " ").replace("\n", " ")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", text).strip().lower()


def tokens(text: str) -> list[str]:
    return _WORD.findall(normalize(text))


def _tfidf_vectors(docs: Sequence[str]) -> list[dict[str, float]]:
    tokenised = [tokens(d) for d in docs]
    n = len(tokenised)
    df: Counter[str] = Counter()
    for toks in tokenised:
        df.update(set(toks))
    vectors: list[dict[str, float]] = []
    for toks in tokenised:
        tf = Counter(toks)
        total = sum(tf.values()) or 1
        vec = {
            term: (count / total) * math.log((n + 1) / (df[term] + 1)) + 1e-12
            for term, count in tf.items()
        }
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        vectors.append({t: v / norm for t, v in vec.items()})
    return vectors


def rank_by_similarity(query: str, candidates: Sequence[str]) -> list[tuple[int, float]]:
    """Return (index, cosine) for each candidate, sorted most-similar first.

    Ties break on the original index so the ordering is fully deterministic.
    """
    if not candidates:
        return []
    vectors = _tfidf_vectors([query, *candidates])
    qv = vectors[0]
    scored = []
    for i, cv in enumerate(vectors[1:]):
        shared = set(qv) & set(cv)
        scored.append((i, sum(qv[t] * cv[t] for t in shared)))
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored


def any_match(patterns: Iterable[re.Pattern[str]], text: str) -> bool:
    return any(p.search(text) for p in patterns)


def matched_patterns(patterns: Iterable[re.Pattern[str]], text: str) -> list[str]:
    """Return the concrete substrings that fired, for explainable logging."""
    hits: list[str] = []
    for pattern in patterns:
        found = pattern.search(text)
        if found:
            hits.append(found.group(0).strip())
    return hits
