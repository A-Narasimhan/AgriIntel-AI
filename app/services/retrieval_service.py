"""
Agricultural knowledge retrieval service.

Supports:
- Semantic-only retrieval via ChromaDB cosine similarity
- BM25 lexical retrieval over existing indexed chunks
- Hybrid retrieval combining semantic + BM25 via Reciprocal Rank Fusion (RRF)

All modes preserve crop-specific filtering and source/page metadata without
modifying existing ChromaDB vectors. Also exposes retrieve_with_trace() to
return real per-stage candidates, ranks, scores, and timings.
"""

from typing import Any, Dict, List, Optional
import time

from app.core.config import settings
from app.core.schemas import RetrievedChunk
from app.services.embedding_service import embedding_service
from app.rag.vector_store import vector_store
from app.rag.metadata import normalize_crop_name
from app.rag.bm25 import BM25Index, reciprocal_rank_fusion


class RetrievalService:
    """Orchestrates dense semantic, BM25 lexical, and RRF hybrid retrieval."""

    def __init__(self, embedding=None, store=None):
        self.embedding = embedding or embedding_service
        self.vector_store = store or vector_store
        self._bm25_cache: Dict[Optional[str], BM25Index] = {}
        self._bm25_cached_count: int = -1

    def _get_bm25_index(self, normalized_crop: Optional[str]) -> BM25Index:
        """
        Return a cached BM25Index built from existing ChromaDB chunks.
        Cache invalidates automatically if the vector store chunk count changes.
        """
        current_count = self.vector_store.count()
        if current_count != self._bm25_cached_count:
            self._bm25_cache.clear()
            self._bm25_cached_count = current_count

        cache_key = (
            normalized_crop
            if normalized_crop and normalized_crop in settings.supported_crops
            else None
        )
        if cache_key not in self._bm25_cache:
            chunks = self.vector_store.get_all_chunks(crop=cache_key)
            self._bm25_cache[cache_key] = BM25Index(chunks)

        return self._bm25_cache[cache_key]

    def retrieve_with_trace(
        self,
        query: str,
        crop: Optional[str] = None,
        top_k: Optional[int] = None,
        mode: Optional[str] = None,
        rrf_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Execute retrieval and capture real per-stage candidates, ranks, scores, and timings.
        """
        k = top_k or settings.default_top_k
        active_mode = (mode or settings.retrieval_mode or "hybrid").lower()
        fusion_k = settings.rrf_k if rrf_k is None else rrf_k
        normalized_crop = normalize_crop_name(crop)
        crop_filter_applied = bool(
            normalized_crop and normalized_crop in settings.supported_crops
        )

        if active_mode not in ("semantic", "bm25", "hybrid"):
            raise ValueError(
                f"Unsupported retrieval mode '{active_mode}'. Expected 'semantic', 'bm25', or 'hybrid'."
            )

        candidate_k = max(k, settings.hybrid_candidate_k) if active_mode == "hybrid" else k
        semantic_results: List[RetrievedChunk] = []
        bm25_results: List[RetrievedChunk] = []
        final_results: List[RetrievedChunk] = []
        timings: Dict[str, float] = {}

        t_total_start = time.perf_counter()

        if active_mode == "bm25":
            t0 = time.perf_counter()
            bm25_index = self._get_bm25_index(normalized_crop)
            bm25_results = bm25_index.search(query=query, crop=normalized_crop, top_k=k)
            timings["bm25_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            final_results = bm25_results
        else:
            t_emb = time.perf_counter()
            query_vector = self.embedding.embed_query(query)
            timings["embedding_ms"] = round((time.perf_counter() - t_emb) * 1000.0, 2)

            if query_vector:
                t_sem = time.perf_counter()
                semantic_results = self.vector_store.search(
                    query_embedding=query_vector,
                    crop=normalized_crop,
                    top_k=candidate_k if active_mode == "hybrid" else k,
                )
                timings["semantic_ms"] = round((time.perf_counter() - t_sem) * 1000.0, 2)

                if active_mode == "semantic":
                    final_results = semantic_results
                else:
                    t_bm25 = time.perf_counter()
                    bm25_index = self._get_bm25_index(normalized_crop)
                    bm25_results = bm25_index.search(
                        query=query,
                        crop=normalized_crop,
                        top_k=candidate_k,
                    )
                    timings["bm25_ms"] = round((time.perf_counter() - t_bm25) * 1000.0, 2)

                    t_rrf = time.perf_counter()
                    final_results = reciprocal_rank_fusion(
                        ranked_lists=[semantic_results, bm25_results],
                        k=fusion_k,
                        top_k=k,
                    )
                    timings["rrf_ms"] = round((time.perf_counter() - t_rrf) * 1000.0, 2)

        timings["total_ms"] = round((time.perf_counter() - t_total_start) * 1000.0, 2)

        return {
            "mode": active_mode,
            "rrf_k": fusion_k if active_mode == "hybrid" else None,
            "candidate_k": candidate_k,
            "top_k": k,
            "normalized_crop": normalized_crop,
            "crop_filter_applied": crop_filter_applied,
            "semantic_results": semantic_results,
            "bm25_results": bm25_results,
            "results": final_results,
            "timings_ms": timings,
        }

    def retrieve(
        self,
        query: str,
        crop: Optional[str] = None,
        top_k: Optional[int] = None,
        mode: Optional[str] = None,
        rrf_k: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        """
        Retrieve relevant agricultural evidence chunks.
        If crop is specified, retrieval is filtered to documents for that crop.
        """
        trace = self.retrieve_with_trace(
            query=query,
            crop=crop,
            top_k=top_k,
            mode=mode,
            rrf_k=rrf_k,
        )
        return trace["results"]


# Global instance
retrieval_service = RetrievalService()
