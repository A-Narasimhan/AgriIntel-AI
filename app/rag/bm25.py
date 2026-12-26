"""
BM25 lexical search and Reciprocal Rank Fusion (RRF) utilities.

Uses pure Python (no external BM25 dependency required) to score existing
indexed agricultural chunks without modifying ChromaDB vectors.
"""

from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple
import math
import re

from app.core.schemas import RetrievedChunk
from app.rag.metadata import normalize_crop_name

TOKEN_RE = re.compile(r"[a-z0-9]+")
TOC_DOTTED_LEADER_RE = re.compile(r"\.{4,}\s*\d+\b")


def _is_toc_chunk(text: str) -> bool:
    """Detect obvious dotted table-of-contents lines (e.g., 'Title .... 19')."""
    return bool(TOC_DOTTED_LEADER_RE.search(text or ""))


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokenizer for BM25 lexical scoring."""
    if not text:
        return []
    return TOKEN_RE.findall(text.lower())


def _chunk_identity(chunk: RetrievedChunk) -> str:
    """Stable key for matching the same chunk across dense and BM25 rankings."""
    if chunk.chunk_id:
        return chunk.chunk_id
    return f"{chunk.source}|p{chunk.page}|{chunk.crop}|{' '.join((chunk.text or '').split())}"


def _normalized_text_key(text: str) -> str:
    """Whitespace-collapsed text key used to suppress exact duplicate chunk text."""
    return " ".join((text or "").split())


class BM25Index:
    """In-memory BM25Okapi lexical retriever built over RetrievedChunk objects."""

    def __init__(
        self,
        chunks: Sequence[RetrievedChunk],
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.k1 = k1
        self.b = b
        self.chunks: List[RetrievedChunk] = list(chunks)
        self.n_docs: int = len(self.chunks)
        self._doc_term_freqs: List[Counter] = []
        self._doc_lengths: List[int] = []
        self._doc_crops: List[Optional[str]] = []
        self._idf: Dict[str, float] = {}
        self._avgdl: float = 0.0
        self._build()

    def _build(self) -> None:
        if self.n_docs == 0:
            return

        df: Counter = Counter()
        total_len = 0

        for chunk in self.chunks:
            tokens = tokenize(chunk.text)
            tf = Counter(tokens)
            doc_len = len(tokens)
            self._doc_term_freqs.append(tf)
            self._doc_lengths.append(doc_len)
            self._doc_crops.append(normalize_crop_name(chunk.crop))
            total_len += doc_len
            for term in tf:
                df[term] += 1

        self._avgdl = (total_len / self.n_docs) if self.n_docs > 0 else 0.0
        for term, doc_freq in df.items():
            # Non-negative BM25 IDF variant (log(1 + ...)) avoids negative scores on common terms.
            self._idf[term] = math.log(1.0 + (self.n_docs - doc_freq + 0.5) / (doc_freq + 0.5))

    def search(
        self,
        query: str,
        crop: Optional[str] = None,
        top_k: int = 20,
    ) -> List[RetrievedChunk]:
        """Score and return top-K chunks matching query terms, optionally filtered by crop."""
        if self.n_docs == 0 or top_k <= 0:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        unique_query_terms = set(query_tokens)
        target_crop = normalize_crop_name(crop)
        scored: List[Tuple[float, str, RetrievedChunk]] = []

        for idx, chunk in enumerate(self.chunks):
            if target_crop and self._doc_crops[idx] != target_crop:
                continue

            if _is_toc_chunk(chunk.text):
                continue

            tf = self._doc_term_freqs[idx]
            doc_len = self._doc_lengths[idx]
            if doc_len == 0 or self._avgdl == 0.0:
                continue

            score = 0.0
            matched_unique = 0
            for term in unique_query_terms:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                matched_unique += 1
                idf = self._idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (doc_len / self._avgdl))
                score += idf * ((freq * (self.k1 + 1.0)) / denom)

            if score > 0.0:
                # Account for repeated query terms symmetrically while boosting broader term coverage
                coverage = matched_unique / len(unique_query_terms)
                score *= 0.5 + 0.5 * coverage
                scored.append((score, _chunk_identity(chunk), chunk))

        # Sort by descending score, then chunk identity for deterministic tie-breaking.
        scored.sort(key=lambda item: (-item[0], item[1]))

        results: List[RetrievedChunk] = []
        for score, _, chunk in scored[:top_k]:
            results.append(chunk.model_copy(update={"score": round(score, 4)}))
        return results


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievedChunk]],
    k: int = 60,
    top_k: int = 4,
) -> List[RetrievedChunk]:
    """
    Combine multiple ranked chunk lists using Reciprocal Rank Fusion (RRF):
        RRF(d) = sum(1 / (k + rank_i(d)))
    where rank_i(d) is the 1-indexed position of chunk d in list i.

    Deduplicates identical chunk IDs by fusing their scores, and suppresses
    exact duplicate chunk text copies in the final top-K output (keeping the
    highest-scoring instance).
    """
    if k < 0:
        raise ValueError("RRF parameter k must be non-negative.")
    if top_k <= 0:
        return []

    fused_scores: Dict[str, float] = {}
    best_ranks: Dict[str, int] = {}
    chunks_by_key: Dict[str, RetrievedChunk] = {}

    for ranked in ranked_lists:
        seen_in_list = set()
        for rank, chunk in enumerate(ranked, start=1):
            key = _chunk_identity(chunk)
            if key in seen_in_list:
                continue
            seen_in_list.add(key)

            fused_scores[key] = fused_scores.get(key, 0.0) + (1.0 / (k + rank))
            if key not in best_ranks or rank < best_ranks[key]:
                best_ranks[key] = rank
            if key not in chunks_by_key:
                chunks_by_key[key] = chunk

    ordered_keys = sorted(
        fused_scores.keys(),
        key=lambda key: (-fused_scores[key], best_ranks[key], key),
    )

    fused_results: List[RetrievedChunk] = []
    seen_texts = set()
    for key in ordered_keys:
        chunk = chunks_by_key[key]
        text_key = _normalized_text_key(chunk.text)
        if text_key in seen_texts:
            continue
        seen_texts.add(text_key)

        fused_results.append(chunk.model_copy(update={"score": round(fused_scores[key], 6)}))
        if len(fused_results) >= top_k:
            break

    return fused_results
