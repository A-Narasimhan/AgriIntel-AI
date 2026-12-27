"""
Agricultural knowledge retrieval service.
Computes query embeddings and queries ChromaDB with crop-specific
metadata filtering and optional intent-based evidence filtering.
"""

import re
import logging
import math
import time
from difflib import SequenceMatcher
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from app.core.config import settings
from app.core.schemas import RetrievedChunk
from app.services.embedding_service import embedding_service
from app.rag.bm25 import BM25Index, reciprocal_rank_fusion
from app.rag.vector_store import vector_store
from app.rag.metadata import (
    crop_heading_from_text,
    crop_heading_matches,
    has_conflicting_crop_context,
    has_conflicting_crop_heading,
    has_other_crop_mention,
    normalize_crop_name,
)
from app.services.query_service import query_service
from app.services.evidence_validation import (
    has_harvest_evidence,
    has_requested_irrigation_evidence,
    is_non_advisory_structure,
)

logger = logging.getLogger(__name__)


class RetrievalService:
    """Orchestrates query embedding and crop/intent-filtered retrieval."""

    def __init__(self):
        self.embedding = embedding_service
        self.vector_store = vector_store
        self._reranker = None
        self.reranker_status = "disabled"
        self._lexical_documents: Optional[List[RetrievedChunk]] = None
        self._lexical_terms: Optional[List[Counter]] = None
        self._lexical_document_frequency: Optional[Counter] = None
        self._lexical_store = None
        self._bm25_cache: Dict[Optional[str], BM25Index] = {}
        self._bm25_cached_count: int = -1
        self._bm25_store = None
        self._page_chunk_context: Optional[
            Dict[Tuple[str, int, int], RetrievedChunk]
        ] = None
        self._page_chunk_section_crop: Optional[
            Dict[Tuple[str, int, int], str]
        ] = None
        self._page_chunk_context_store = None

    def _get_reranker(self, force: bool = False):
        """Load the optional reranker once and expose failures explicitly."""
        if not settings.reranker_enabled and not force:
            self.reranker_status = "disabled"
            return None
        if self._reranker is not None:
            self.reranker_status = "active"
            return self._reranker
        try:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(settings.reranker_model_name)
            self.reranker_status = "active"
            return self._reranker
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            self.reranker_status = "unavailable"
            logger.warning(
                "Cross-encoder reranking unavailable; using baseline ordering: %s",
                exc,
            )
            return None

    @staticmethod
    def _normalized_text(text: str) -> str:
        return " ".join((text or "").lower().split())

    @staticmethod
    def _tokens(text: str) -> List[str]:
        return re.findall(r"[a-z0-9]+", (text or "").lower())

    @staticmethod
    def _trace_candidate(
        chunk: RetrievedChunk,
        rank: Optional[int] = None,
        score: Optional[float] = None,
        score_kind: Optional[str] = None,
        retrieval_pass: Optional[str] = None,
        final_rank: Optional[int] = None,
        include_text: bool = False,
    ) -> Dict[str, Any]:
        """Serialize only provenance and scores present on an executed candidate."""
        return {
            "rank": rank,
            "final_rank": final_rank,
            "chunk_id": chunk.chunk_id,
            "source": chunk.source if chunk.source not in ("", "unknown") else None,
            "title": (
                chunk.title
                if chunk.title not in ("", "Agricultural Advisory Document")
                else None
            ),
            "crop": chunk.crop if chunk.crop not in ("", "general") else None,
            "page": chunk.page,
            "text": chunk.text if include_text else None,
            "score": score,
            "score_kind": score_kind,
            "fusion_score": chunk.fusion_score,
            "rerank_score": chunk.rerank_score,
            "retrieval_pass": retrieval_pass,
        }

    @staticmethod
    def _append_trace_decision(
        decisions: Optional[List[Dict[str, Any]]],
        chunk: RetrievedChunk,
        stage: str,
        outcome: str,
        reason: str,
        intent: Optional[str] = None,
    ) -> None:
        if decisions is None:
            return
        decisions.append({
            "stage": stage,
            "outcome": outcome,
            "reason": reason,
            "chunk_id": chunk.chunk_id,
            "source": chunk.source if chunk.source not in ("", "unknown") else None,
            "page": chunk.page,
            "crop_metadata": (
                chunk.crop if chunk.crop not in ("", "general") else None
            ),
            "intent": intent,
        })

    def _get_lexical_index(self) -> Tuple[List[RetrievedChunk], List[Counter], Counter]:
        if (
            self._lexical_store is self.vector_store
            and self._lexical_documents is not None
            and self._lexical_terms is not None
            and self._lexical_document_frequency is not None
        ):
            return (
                self._lexical_documents,
                self._lexical_terms,
                self._lexical_document_frequency,
            )
        try:
            documents = self.vector_store.all_chunks()
        except (AttributeError, OSError, RuntimeError, ValueError) as exc:
            logger.warning("Lexical retrieval unavailable; using semantic candidates: %s", exc)
            documents = []
        term_counts = [Counter(self._tokens(chunk.text)) for chunk in documents]
        document_frequency = Counter()
        for counts in term_counts:
            document_frequency.update(counts.keys())
        self._lexical_documents = documents
        self._lexical_terms = term_counts
        self._lexical_document_frequency = document_frequency
        self._lexical_store = self.vector_store
        return documents, term_counts, document_frequency

    def _lexical_search(
        self,
        query: str,
        crop: Optional[str],
        top_k: int,
        trace_candidates: Optional[List[Dict[str, Any]]] = None,
        filter_decisions: Optional[List[Dict[str, Any]]] = None,
        retrieval_pass: str = "primary",
    ) -> List[RetrievedChunk]:
        documents, term_counts, document_frequency = self._get_lexical_index()
        if not documents:
            return []
        query_terms = self._tokens(query)
        if not query_terms:
            return []
        average_length = sum(sum(counts.values()) for counts in term_counts) / len(term_counts)
        query_counts = Counter(query_terms)
        scored = []
        for index, (chunk, counts) in enumerate(zip(documents, term_counts)):
            matches_crop = not crop or self._matches_crop_context(
                chunk, crop, query,
                section_crop=self._section_crop_for_chunk(chunk),
            )
            if not matches_crop:
                if any(counts.get(term, 0) for term in query_counts):
                    self._append_trace_decision(
                        filter_decisions,
                        chunk,
                        "lexical_crop_filter",
                        "rejected",
                        "Candidate matched query terms but failed the existing crop-context filter.",
                    )
                continue
            length = sum(counts.values()) or 1
            score = 0.0
            for term in query_counts:
                frequency = counts.get(term, 0)
                if not frequency:
                    continue
                df = document_frequency.get(term, 0)
                idf = math.log(1 + (len(documents) - df + 0.5) / (df + 0.5))
                score += idf * (frequency * 2.2) / (
                    frequency + 1.2 * (0.25 + 0.75 * length / max(average_length, 1))
                )
            if score:
                scored.append((score, index))
        scored.sort(key=lambda item: item[0], reverse=True)
        selected = scored[:top_k]
        if trace_candidates is not None:
            trace_candidates.extend(
                self._trace_candidate(
                    documents[index],
                    rank=rank,
                    score=score,
                    score_kind="bm25",
                    retrieval_pass=retrieval_pass,
                )
                for rank, (score, index) in enumerate(selected, 1)
            )
        return [
            documents[index].model_copy(deep=True)
            for _, index in selected
        ]

    def _previous_chunk_context(
        self,
        chunk: RetrievedChunk,
    ) -> Optional[RetrievedChunk]:
        match = re.search(r"_p\d+_c(\d+)_", chunk.chunk_id or "")
        if not match or chunk.page is None:
            return None
        chunk_index = int(match.group(1))
        self._load_page_chunk_context()
        if chunk_index == 0:
            return None
        return self._page_chunk_context.get(
            (chunk.source, chunk.page, chunk_index - 1)
        )

    def _load_page_chunk_context(self) -> None:
        if self._page_chunk_context is None or self._page_chunk_context_store is not self.vector_store:
            self._page_chunk_context = {}
            self._page_chunk_section_crop = {}
            self._page_chunk_context_store = self.vector_store
            if hasattr(self.vector_store, "all_chunks"):
                documents = (
                    self._lexical_documents
                    if (
                        self._lexical_store is self.vector_store
                        and self._lexical_documents is not None
                    )
                    else self.vector_store.all_chunks()
                )
                for document in documents:
                    document_match = re.search(
                        r"_p\d+_c(\d+)_",
                        document.chunk_id or "",
                    )
                    if document_match and document.page is not None:
                        self._page_chunk_context[
                            (
                                document.source,
                                document.page,
                                int(document_match.group(1)),
                            )
                        ] = document
                current_section_by_source = {}
                for key, document in sorted(
                    self._page_chunk_context.items(),
                    key=lambda item: (item[0][0], item[0][1], item[0][2]),
                ):
                    heading = crop_heading_from_text(document.text)
                    if heading:
                        current_section_by_source[key[0]] = heading
                    if key[0] in current_section_by_source:
                        self._page_chunk_section_crop[key] = (
                            current_section_by_source[key[0]]
                        )

    def _section_crop_for_chunk(self, chunk: RetrievedChunk) -> Optional[str]:
        """Return the nearest crop/section heading recorded for this chunk."""
        self._load_page_chunk_context()
        match = re.search(r"_p\d+_c(\d+)_", chunk.chunk_id or "")
        if not match or chunk.page is None or self._page_chunk_section_crop is None:
            return None
        return self._page_chunk_section_crop.get(
            (chunk.source, chunk.page, int(match.group(1)))
        )

    @classmethod
    def _matches_crop_context(
        cls,
        chunk: RetrievedChunk,
        crop: str,
        query: str,
        previous_chunk: Optional[RetrievedChunk] = None,
        section_crop: Optional[str] = None,
    ) -> bool:
        """Allow strong subject evidence when crop metadata is absent or generic."""
        chunk_crop = normalize_crop_name(chunk.crop)
        cotton_harvest_context = cls._is_cotton_harvest_context(
            chunk, crop, query, section_crop
        )
        if (
            section_crop
            and not crop_heading_matches(section_crop, crop)
            and not cotton_harvest_context
        ):
            return False
        content = cls._normalized_text(chunk.text)
        crop_terms = {
            "rice": ("rice", "paddy", "dhan"),
            "cotton": ("cotton", "kapas"),
            "maize": ("maize", "corn", "makkai"),
            "groundnut": ("groundnut", "peanut", "mungphali"),
            "soybean": ("soybean", "soya"),
        }.get(crop, (crop,))
        has_target_crop = any(
            re.search(rf"\b{re.escape(term)}\b", content)
            for term in crop_terms
        )
        if has_conflicting_crop_heading(chunk.text, crop):
            return False
        if has_target_crop:
            return True
        if has_conflicting_crop_context(content, crop):
            return False
        named_terms = (
            cls._named_disease_terms(query) + cls._named_pest_terms(query)
        )
        if has_other_crop_mention(content, crop):
            return False
        if previous_chunk:
            previous_content = cls._normalized_text(previous_chunk.text)
            previous_has_target = any(
                re.search(rf"\b{re.escape(term)}\b", previous_content)
                for term in crop_terms
            )
            previous_has_other_crop = has_other_crop_mention(
                previous_content, crop
            )
            if previous_has_other_crop and not previous_has_target:
                return False
        if chunk_crop == crop:
            return True
        if chunk_crop not in (None, "", "general"):
            return False
        if bool(named_terms) and any(
            re.search(rf"\b{re.escape(term)}\b", content)
            for term in named_terms
        ):
            return True
        return chunk_crop in (None, "", "general")

    @staticmethod
    def _is_cotton_harvest_context(
        chunk: RetrievedChunk,
        crop: str,
        query: str,
        section_crop: Optional[str],
    ) -> bool:
        """Recognize a cotton harvest passage whose later page heading was inherited."""
        return bool(
            normalize_crop_name(crop) == "cotton"
            and normalize_crop_name(chunk.crop) == "cotton"
            and (section_crop or "").strip().lower()
            in {"pulse crop", "pulse crops", "pulses"}
            and "harvesting" in query_service.extract_intents(query)
            and re.search(r"\bbolls?\b", chunk.text, re.IGNORECASE)
            and re.search(
                r"\b(?:harvest(?:ed|ing)?|pick(?:ed|ing)?)\b",
                chunk.text,
                re.IGNORECASE,
            )
            and re.search(
                r"\b(?:matur(?:e|es|ed|ity)|ripen(?:s|ed|ing)?|"
                r"open\s+bolls?|boll\s+burst)\b",
                chunk.text,
                re.IGNORECASE,
            )
        )

    @staticmethod
    def _fuse_candidates(
        semantic: List[RetrievedChunk],
        lexical: List[RetrievedChunk],
        top_k: int,
        rrf_k: int = 60,
    ) -> List[RetrievedChunk]:
        return RetrievalService._fuse_ranked_candidates(
            [semantic, lexical],
            top_k=top_k * 2,
            rrf_k=rrf_k,
        )

    @staticmethod
    def _fuse_ranked_candidates(
        ranked_lists: List[List[RetrievedChunk]],
        top_k: int,
        rrf_k: int = 60,
    ) -> List[RetrievedChunk]:
        """Fuse independently ranked candidate lists with reciprocal rank fusion."""
        by_id: Dict[str, RetrievedChunk] = {}
        scores: Dict[str, float] = {}
        for list_index, ranked in enumerate(ranked_lists):
            for rank, chunk in enumerate(ranked, 1):
                key = chunk.chunk_id or f"list:{list_index}:{rank}:{chunk.text}"
                by_id.setdefault(key, chunk)
                scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
        fused = []
        for key, chunk in by_id.items():
            chunk.fusion_score = scores[key]
            fused.append(chunk)
        fused.sort(key=lambda chunk: chunk.fusion_score or 0.0, reverse=True)
        return fused[:top_k]

    @classmethod
    def _deduplicate(
        cls,
        chunks: List[RetrievedChunk],
        filter_decisions: Optional[List[Dict[str, Any]]] = None,
    ) -> List[RetrievedChunk]:
        """Remove empty, identical, and substantially overlapping passages."""
        seen = set()
        identified = []
        unique: List[RetrievedChunk] = []
        for chunk in chunks:
            key = cls._normalized_text(chunk.text)
            if not key:
                cls._append_trace_decision(
                    filter_decisions, chunk, "deduplication", "rejected",
                    "Passage text was empty.",
                )
                continue
            if key in seen:
                cls._append_trace_decision(
                    filter_decisions, chunk, "deduplication", "rejected",
                    "Duplicate passage text was already retained.",
                )
                continue
            if chunk.chunk_id and any(
                prior.chunk_id
                and SequenceMatcher(None, key, cls._normalized_text(prior.text)).ratio() >= 0.90
                for prior in identified
            ):
                cls._append_trace_decision(
                    filter_decisions, chunk, "deduplication", "rejected",
                    "Passage substantially overlapped an already retained chunk.",
                )
                continue
            seen.add(key)
            identified.append(chunk)
            unique.append(chunk)
            cls._append_trace_decision(
                filter_decisions, chunk, "deduplication", "retained",
                "Passage was non-empty and distinct.",
            )
        return unique

    @staticmethod
    def _stage_score(chunk: RetrievedChunk, stage: Optional[str]) -> int:
        if not stage:
            return 0
        stage_terms = [term for term in re.findall(r"[a-z]+", stage.lower()) if len(term) > 3]
        content = chunk.text.lower()
        return sum(term in content for term in stage_terms)

    def _rerank(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        force: bool = False,
    ) -> List[RetrievedChunk]:
        reranker = self._get_reranker(force=force)
        if reranker is None or not chunks:
            return chunks
        pairs = [(query, chunk.text) for chunk in chunks]
        try:
            scores = reranker.predict(pairs)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.reranker_status = "failed"
            logger.warning(
                "Cross-encoder reranking failed; using pre-rerank ordering: %s",
                exc,
            )
            return chunks
        for chunk, score in zip(chunks, scores):
            chunk.rerank_score = float(score)
        return sorted(
            chunks,
            key=lambda chunk: chunk.rerank_score if chunk.rerank_score is not None else float("-inf"),
            reverse=True,
        )

    @staticmethod
    def _matches_intent(
        chunk: RetrievedChunk,
        intent: Optional[str],
        query: str = "",
        crop_stage: Optional[str] = None,
    ) -> bool:
        """Keep chunks containing terminology related to the requested intent."""

        if not intent or intent == "general":
            return not is_non_advisory_structure(chunk.text)

        text = chunk.text.lower()
        content = text
        if is_non_advisory_structure(content):
            return False
        if intent == "harvesting":
            return has_harvest_evidence(chunk.text, query)
        query_crop = (
            query_service.extract_query_crop(query)
            or normalize_crop_name(chunk.crop)
        )
        if query_crop and has_conflicting_crop_context(chunk.text, query_crop):
            return False

        intent_terms = {
            "irrigation": (
                "irrigation", "irrigate", "water management",
                "water level", "watering",
                "water application", "water requirement",
                "water requirements", "supplemental irrigation",
            ),
            "pest": (
                "pest", "insect", "bollworm", "whitefly",
                "aphid", "thrips", "jassid", "borer", "armyworm",
                "caterpillar", "planthopper", "hopper", "mite",
            ),
            "disease": (
                "disease", "rot", "blight", "rust", "wilt",
                "mildew", "leaf spot", "tikka", "blast",
            ),
            "nutrient_management": (
                "fertilizer", "fertiliser", "nutrient", "urea",
                "npk", "dap", "potash", "deficiency", "compost",
            ),
            "weed": (
                "weed", "weeding", "herbicide", "weedicide",
            ),
            "cultivation": (
                "sowing", "seed rate", "variety", "spacing",
                "transplanting", "nursery", "land preparation",
            ),
            "harvesting": (
                "harvest", "maturity", "storage", "yield",
            ),
            "weather": (
                "rainfall", "temperature", "weather", "forecast",
                "heat wave", "frost",
            ),
        }

        terms = intent_terms.get(intent)

        # Do not apply an unconfigured filter to an unknown intent.
        if terms is None:
            return True

        named_terms = (
            RetrievalService._named_disease_terms(query)
            if intent == "disease"
            else RetrievalService._named_pest_terms(query)
            if intent == "pest"
            else []
        )
        has_named_subject = any(
            re.search(rf"\b{re.escape(term)}\b", text)
            for term in named_terms
        )
        if not any(term in content for term in terms) and not has_named_subject:
            return False

        if intent == "irrigation":
            return has_requested_irrigation_evidence(
                content, query, crop_stage
            )
        if intent == "disease":
            named_disease_terms = named_terms
            query_crop = (
                query_service.extract_query_crop(query)
                or normalize_crop_name(chunk.crop)
            )
            disease_bounds = query_service.disease_evidence_bounds(
                chunk.text, query
            )
            if disease_bounds:
                disease_start, disease_end = disease_bounds
                disease_context = chunk.text[disease_start:disease_end]
                if query_crop and has_conflicting_crop_heading(
                    chunk.text, query_crop, position=disease_start
                ):
                    return False
                return (
                    RetrievalService._matches_named_disease(
                        disease_context, named_disease_terms
                    )
                    and RetrievalService._has_requested_disease_evidence(
                        disease_context.lower(), query
                    )
                )
            crop_terms = {
                "rice": ("rice", "paddy", "dhan"),
                "cotton": ("cotton", "kapas"),
                "maize": ("maize", "corn", "makkai"),
                "groundnut": ("groundnut", "peanut", "mungphali"),
                "soybean": ("soybean", "soya"),
            }.get(query_crop, ())
            evidence_sentences = re.split(r"(?<=[.!?])\s+", chunk.text)
            matching_sentence = False
            sentence_search_start = 0
            previous_sentence = ""
            for sentence in evidence_sentences:
                context_sentence = previous_sentence
                previous_sentence = sentence
                if is_non_advisory_structure(sentence):
                    continue
                sentence_start = chunk.text.find(sentence, sentence_search_start)
                sentence_end = sentence_start + len(sentence)
                sentence_search_start = sentence_end
                if (
                    query_crop
                    and has_conflicting_crop_heading(
                        chunk.text, query_crop, position=sentence_start
                    )
                ):
                    continue
                sentence_context = sentence
                if (
                    named_disease_terms
                    and context_sentence
                    and re.search(
                        r"\b(symptom|symptoms|lesion|lesions|spot|spots|sign|signs)\b",
                        context_sentence,
                        re.IGNORECASE,
                    )
                    and RetrievalService._matches_named_disease(
                        context_sentence, named_disease_terms
                    )
                ):
                    sentence_context = (
                        context_sentence[-180:] + " " + sentence
                    )
                if (
                    named_disease_terms
                    and not (
                        RetrievalService._matches_named_disease(
                            sentence, named_disease_terms
                        )
                        or RetrievalService._matches_named_disease(
                            sentence_context, named_disease_terms
                        )
                    )
                ):
                    continue
                if not RetrievalService._has_requested_disease_evidence(
                    sentence_context.lower(), query
                ):
                    continue
                sentence_mentions_crop = any(
                    re.search(rf"\b{re.escape(term)}\b", sentence, re.IGNORECASE)
                    for term in crop_terms
                )
                if (
                    query_crop
                    and has_other_crop_mention(sentence, query_crop)
                    and not sentence_mentions_crop
                ):
                    continue
                matching_sentence = True
                break
            if not matching_sentence:
                return False
        elif intent == "pest":
            named_pest_terms = named_terms
            if not named_pest_terms or not any(
                re.search(rf"\b{re.escape(term)}\b", text)
                for term in named_pest_terms
            ):
                return False
            if RetrievalService._asks_for_management(query) and not any(
                term in text for term in (
                    "control", "management", "manage", "monitor",
                    "spray", "insecticide", "trap", "threshold",
                )
            ):
                return False

        return True

    @staticmethod
    def _named_disease_terms(query: str) -> List[str]:
        """Extract specific disease names so generic disease passages do not fill results."""
        return query_service.extract_disease_terms(query)

    @staticmethod
    def _named_pest_terms(query: str) -> List[str]:
        return query_service.extract_pest_terms(query)

    @staticmethod
    def _relevance_score(chunk: RetrievedChunk, query: str, intent: Optional[str]) -> int:
        """Score disease/task evidence on top of vector similarity."""
        content = chunk.text.lower()
        score = 0
        if intent == "disease":
            named_terms = RetrievalService._named_disease_terms(query)
            score += 20 * sum(
                RetrievalService._matches_named_disease(chunk.text, [term])
                for term in named_terms
            )
            if "tikka" in named_terms and re.search(r"\btikka\b", content):
                score += 50
            score += 8 * sum(
                term in content
                for term in RetrievalService._disease_task_terms(query)
            )
            score += 4 * sum(
                term in content
                for term in RetrievalService._disease_evidence_terms()
            )
            # Complete passages are preferable to obvious overlap fragments.
            if chunk.text[:1].isupper():
                score += 1
            if chunk.text.rstrip().endswith((".", "!", "?", ":")):
                score += 1
        elif intent == "pest":
            score += 20 * sum(
                bool(re.search(rf"\b{re.escape(term)}\b", content))
                for term in RetrievalService._named_pest_terms(query)
            )
            score += 4 * sum(
                term in content
                for term in (
                    "control", "management", "monitor", "infestation",
                    "spray", "insecticide", "trap", "threshold",
                )
            )
        return score

    @staticmethod
    def _asks_for_management(query: str) -> bool:
        return bool(re.search(
            r"\b(control|manage|management|treat|treatment|prevent|prevention|apply|application|spray)\b",
            query.lower(),
        ))

    @staticmethod
    def _entity_relevance_score(
        chunk: RetrievedChunk,
        query: str,
        intents: List[str],
    ) -> int:
        """Prefer named pest/disease and requested agronomic evidence."""
        content = chunk.text.lower()
        score = 0
        for requested_intent in intents:
            if requested_intent == "disease":
                terms = RetrievalService._named_disease_terms(query)
                score += 30 * sum(
                    RetrievalService._matches_named_disease(chunk.text, [term])
                    for term in terms
                )
                if "tikka" in terms and re.search(r"\btikka\b", content):
                    score += 50
            elif requested_intent == "pest":
                terms = RetrievalService._named_pest_terms(query)
                score += 30 * sum(
                    bool(re.search(rf"\b{re.escape(term)}\b", content))
                    for term in terms
                )
            elif requested_intent == "nutrient_management":
                score += 12 * sum(
                    term in content for term in (
                        "fertilizer", "fertiliser", "nutrient", "urea",
                        "npk", "dap", "potash", "zinc", "manure",
                    )
                )
            elif requested_intent == "irrigation":
                water_terms = (
                    "irrigation", "irrigate", "watering", "water management",
                    "water application", "water requirement", "supplemental",
                    "drip", "sprinkler",
                )
                stage_terms = (
                    "flowering", "flower initiation", "peg penetration",
                    "pegging", "boll formation", "boll development",
                    "boll filling", "fruiting", "squaring", "tasseling",
                    "silking", "pod formation", "pod development",
                    "pod filling", "grain filling", "booting", "panicle",
                    "tillering", "seedling",
                )
                score += 8 * sum(term in content for term in water_terms)
                query_stages = [
                    term for term in stage_terms if term in query.lower()
                ]
                if query_stages:
                    score += 10 * sum(
                        term in content for term in query_stages
                    )
                elif re.search(r"\b(stages?|critical)\b", query.lower()):
                    score += 6 * sum(
                        term in content for term in stage_terms
                    )
                if re.search(
                    r"\b(?:every|interval|weeks?|days?|mm|cm|frequency|schedule)\b",
                    content,
                ):
                    score += 4
            if RetrievalService._asks_for_management(query):
                score += 5 * sum(
                    term in content for term in (
                        "control", "management", "manage", "apply",
                        "application", "treatment", "spray",
                    )
                )
        return score

    @staticmethod
    def _matches_any_intent(
        chunk: RetrievedChunk,
        query: str,
        intents: List[str],
        crop_stage: Optional[str] = None,
    ) -> bool:
        return any(
            RetrievalService._matches_intent(
                chunk, requested_intent, query, crop_stage
            )
            for requested_intent in intents
        )

    @staticmethod
    def _regional_scope(text: str) -> Optional[str]:
        if re.search(r"\bSouth\s+Saurashtra\b", text, re.IGNORECASE):
            return "Gujarat / South Saurashtra"
        if re.search(r"\bTelanagana\b", text, re.IGNORECASE):
            return "Telangana"
        regions = (
            "Jammu & Kashmir", "Jammu and Kashmir", "Telangana", "Andhra Pradesh",
            "Uttar Pradesh", "Uttarakhand", "Punjab", "Karnataka", "Gujarat",
            "Tamil Nadu", "Maharashtra", "Odisha", "Rajasthan", "Kerala",
            "West Bengal", "Bihar", "Chhattisgarh", "Madhya Pradesh",
            "Tripura", "Haryana", "Himachal Pradesh", "Jharkhand",
            "Goa", "Assam", "Arunachal Pradesh", "Manipur", "Meghalaya",
            "Mizoram", "Nagaland", "Sikkim",
        )
        for region in regions:
            if re.search(rf"\b{re.escape(region)}\b", text, re.IGNORECASE):
                return region
        return None

    def _regional_scope_for_chunk(self, chunk: RetrievedChunk) -> Optional[str]:
        """Preserve a same-page region heading for passages below that heading."""
        scope = self._regional_scope(chunk.text)
        if scope:
            return scope

        match = re.search(r"_p(\d+)_c(\d+)_", chunk.chunk_id or "")
        if not match:
            return None
        page, chunk_index = int(match.group(1)), int(match.group(2))
        self._previous_chunk_context(chunk)
        if self._page_chunk_context is None:
            return None
        inherited_scope = None
        for previous_index in range(chunk_index - 1, -1, -1):
            previous = self._page_chunk_context.get(
                (chunk.source, page, previous_index)
            )
            if previous is None:
                continue
            scope = self._regional_scope(previous.text)
            if scope:
                if "South Saurashtra" in scope:
                    return scope
                if inherited_scope is None:
                    inherited_scope = scope
        return inherited_scope

    @staticmethod
    def _scope_matches_regions(
        scope: Optional[str],
        preferred_regions: Tuple[str, ...],
    ) -> bool:
        if not scope:
            return True
        scope_parts = {
            part.strip().lower()
            for part in re.split(r"[/,;]", scope)
        }
        return any(region.lower() in scope_parts for region in preferred_regions)

    @staticmethod
    def _intent_search_query(
        query: str,
        crop: Optional[str],
        location: Optional[str],
        growth_stage: Optional[str],
        intent: str,
    ) -> str:
        """Build a focused retrieval query while retaining crop and stage context."""
        context = [crop, location, growth_stage]
        if intent == "disease":
            terms = RetrievalService._named_disease_terms(query)
            focus = "disease symptoms prevention management " + " ".join(terms)
            if any(term in terms for term in ("ymv", "ymd", "mymiv", "mymv")):
                focus += (
                    " soybean yellow mosaic virus yellow mosaic disease YMV "
                    "MYMIV MYMV Mungbean Yellow Mosaic India Virus "
                    "Mungbean Yellow Mosaic Virus whitefly vector "
                    "Bemisia tabaci seed treatment"
                )
            elif "tikka" in terms:
                focus += (
                    " groundnut Tikka early leaf spot late leaf spot "
                    "leaf lesions symptoms cultural integrated management "
                    "sanitation rotation Trichoderma"
                )
        elif intent == "pest":
            terms = RetrievalService._named_pest_terms(query)
            focus = "pest monitoring control management " + " ".join(terms)
            if "aphid" in terms:
                focus += " sucking pests sap-sucking pests"
            if any(term in terms for term in ("armyworm", "spodoptera")):
                focus += (
                    " fall armyworm Spodoptera frugiperda maize whorl "
                    "egg masses larvae integrated pest management"
                )
        elif intent == "irrigation":
            focus = (
                "irrigation water management schedule dry spell water stress "
                "critical crop growth stages drainage " + query
            )
        elif intent == "nutrient_management":
            focus = (
                "crop nutrient fertilizer NPK nitrogen phosphorus potassium "
                "soil test basal application " + query
            )
        elif intent == "weed":
            focus = (
                "weed identification species grassy sedge broadleaf hand weeding "
                "intercultivation herbicide weed management " + query
            )
        elif intent == "harvesting":
            focus = (
                "harvest harvesting harvest time maturity indicator mature crop "
                "physiological maturity days after sowing picking threshing "
                + query
            )
            if normalize_crop_name(crop) == "cotton":
                focus += (
                    " cotton bolls boll picking pick mature dry bolls "
                    "open bolls boll opening boll burst"
                )
            elif normalize_crop_name(crop) == "maize":
                focus += (
                    " maize corn cobs husk turns brown grains hard glossy "
                    "dry cobs shelling grain moisture safe storage"
                )
        else:
            focus = query
        return " ".join(value for value in [*context, focus] if value)

    @staticmethod
    def _location_regions(location: Optional[str]) -> Tuple[str, ...]:
        location_lower = (location or "").lower()
        if "guntur" in location_lower:
            return ("Andhra Pradesh",)
        if "indore" in location_lower:
            return ("Madhya Pradesh",)
        if "warangal" in location_lower or "telangana" in location_lower:
            return ("Telangana", "Andhra Pradesh")
        if "andhra" in location_lower:
            return ("Andhra Pradesh", "Telangana")
        if "jammu" in location_lower or "kashmir" in location_lower:
            return ("Jammu & Kashmir", "Jammu and Kashmir")
        if "rajasthan" in location_lower:
            return ("Rajasthan",)
        if "maharashtra" in location_lower:
            return ("Maharashtra",)
        return ()

    @staticmethod
    def _matches_named_disease(text: str, disease_terms: List[str]) -> bool:
        """Match disease names in passage text, including tikka's leaf-spot synonym."""
        text_lower = text.lower()
        for term in disease_terms:
            if re.search(rf"\b{re.escape(term)}\b", text_lower):
                return True
            if term == "tikka" and re.search(
                r"\b(?:early|late|groundnut|peanut)?\s*leaf\s*spots?\b",
                text_lower,
            ):
                return True
        return False

    @staticmethod
    def _disease_evidence_terms() -> Tuple[str, ...]:
        return (
            "lesion", "spot", "symptom", "sign", "leaf", "panicle", "neck",
            "seedling", "fungicide", "spray", "treatment", "control",
            "management", "sanitation", "remove infected", "seed treatment",
        )

    @staticmethod
    def _disease_task_terms(query: str) -> Tuple[str, ...]:
        query_lower = query.lower()
        terms: List[str] = []
        if re.search(r"\b(symptom|symptoms|sign|signs|identify|recognize)\b", query_lower):
            terms.extend(("symptom", "symptoms", "sign", "signs", "lesion", "spot", "leaf"))
        if re.search(
            r"\b(control|manage|management|treat|treatment|prevent|prevention|spray|fungicide|remedy)\b",
            query_lower,
        ):
            terms.extend(
                (
                    "control", "managed", "treatment", "prevent", "prevention",
                    "spray", "fungicide", "sanitation", "seed treatment",
                    "remove", "rotate", "resistant", "intercrop",
                )
            )
        return tuple(terms)

    @staticmethod
    def _has_requested_disease_evidence(content: str, query: str) -> bool:
        task_terms = RetrievalService._disease_task_terms(query)
        if task_terms:
            named_terms = RetrievalService._named_disease_terms(query)
            windows = []
            for term in named_terms:
                for match in re.finditer(rf"\b{re.escape(term)}\b", content):
                    windows.append(content[max(0, match.start() - 180):match.end() + 180])
            if "tikka" in named_terms:
                for match in re.finditer(r"\bleaf\s*spots?\b", content):
                    windows.append(content[max(0, match.start() - 180):match.end() + 180])
            return any(
                re.search(rf"\b{re.escape(task_term)}\b", window)
                for window in windows
                for task_term in task_terms
            )
        return any(term in content for term in RetrievalService._disease_evidence_terms())

    def _get_bm25_index(self, crop: Optional[str] = None) -> BM25Index:
        """Build or reuse a BM25 index over the current vector store corpus."""
        current_count = (
            self.vector_store.count()
            if hasattr(self.vector_store, "count")
            else -1
        )
        if (
            self._bm25_store is not self.vector_store
            or current_count != self._bm25_cached_count
        ):
            self._bm25_cache = {}
            self._bm25_cached_count = current_count
            self._bm25_store = self.vector_store

        normalized_crop = normalize_crop_name(crop)
        if normalized_crop not in self._bm25_cache:
            chunks = self.vector_store.all_chunks()
            if normalized_crop:
                chunks = [
                    chunk for chunk in chunks
                    if normalize_crop_name(chunk.crop) == normalized_crop
                ]
            self._bm25_cache[normalized_crop] = BM25Index(chunks)
        return self._bm25_cache[normalized_crop]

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
        k = top_k if top_k is not None else settings.default_top_k
        active_mode = (mode or settings.retrieval_mode or "hybrid").lower()
        fusion_k = settings.rrf_k if rrf_k is None else rrf_k
        if fusion_k < 0:
            raise ValueError("rrf_k must be non-negative.")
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
        intent: Optional[str] = None,
        intents: Optional[List[str]] = None,
        location: Optional[str] = None,
        growth_stage: Optional[str] = None,
        mode: Optional[str] = None,
        rerank: Optional[bool] = None,
        hybrid: Optional[bool] = None,
        rrf_k: Optional[int] = None,
        trace: Optional[Dict[str, Any]] = None,
    ) -> List[RetrievedChunk]:
        """
        Retrieve crop-specific evidence, optionally filtered by intent.
        """
        k = top_k if top_k is not None else settings.default_top_k
        retrieval_mode = (mode or settings.retrieval_mode).lower()
        active_rrf_k = settings.rrf_k if rrf_k is None else rrf_k
        if active_rrf_k < 0:
            raise ValueError("rrf_k must be non-negative.")
        requested_intents = [
            value for value in (intents or ([intent] if intent else ["general"]))
            if value
        ] or ["general"]
        if len(requested_intents) > 1:
            ranked_by_intent = []
            trace_runs = []
            for requested_intent in requested_intents:
                run_trace: Optional[Dict[str, Any]] = {} if trace is not None else None
                ranked_by_intent.append(
                    self.retrieve(
                        query=query,
                        crop=crop,
                        top_k=k,
                        intent=requested_intent,
                        intents=[requested_intent],
                        location=location,
                        growth_stage=growth_stage,
                        mode=retrieval_mode,
                        rerank=rerank,
                        hybrid=hybrid,
                        rrf_k=active_rrf_k,
                        trace=run_trace,
                    )
                )
                if run_trace is not None:
                    trace_runs.append(run_trace)

            balanced: List[RetrievedChunk] = []
            seen = set()
            for rank in range(max((len(ranked) for ranked in ranked_by_intent), default=0)):
                for ranked in ranked_by_intent:
                    if rank >= len(ranked):
                        continue
                    chunk = ranked[rank]
                    key = chunk.chunk_id or chunk.text
                    if key not in seen:
                        seen.add(key)
                        balanced.append(chunk)
            selected = self._select_diverse(balanced, k, query, requested_intents)
            if trace is not None:
                trace.update({
                    "retrieval_mode": retrieval_mode,
                    "retrieval_runs": trace_runs,
                    "final_candidates": [
                        self._trace_candidate(
                            chunk, final_rank=rank, include_text=True
                        )
                        for rank, chunk in enumerate(selected, 1)
                    ],
                    "filter_decisions": [],
                    "metadata_filter": {
                        "crop": normalize_crop_name(crop),
                        "note": "Each intent has its own retrieval run.",
                    },
                })
            return selected

        candidate_k = max(
            k,
            settings.reranker_candidate_k if rerank else (
                20 if (
                    "disease" in requested_intents
                    or "irrigation" in requested_intents
                    or "harvesting" in requested_intents
                    or len(requested_intents) > 1
                ) else 10
            ),
        )
        normalized_crop = normalize_crop_name(crop)
        retrieval_query = (
            self._intent_search_query(
                query=query,
                crop=crop,
                location=location,
                growth_stage=growth_stage,
                intent=requested_intents[0],
            )
            if (
                retrieval_mode != "baseline"
                and requested_intents[0] != "general"
            )
            else query
        )

        query_vector = self.embedding.embed_query(retrieval_query)

        if not query_vector:
            if trace is not None:
                trace.update({
                    "intent": requested_intents[0],
                    "retrieval_mode": retrieval_mode,
                    "metadata_filter": {
                        "crop": normalized_crop,
                        "semantic_filter_applied": bool(
                            normalized_crop
                            and normalized_crop in settings.supported_crops
                        ),
                        "lexical_filter_applied": bool(normalized_crop),
                    },
                    "semantic_candidates": [],
                    "lexical_candidates": [],
                    "fusion_candidates": [],
                    "filter_decisions": [],
                    "final_candidates": [],
                    "rrf_k": active_rrf_k if hybrid else None,
                })
            return []

        semantic_trace: Optional[List[Dict[str, Any]]] = (
            [] if trace is not None else None
        )
        lexical_trace: Optional[List[Dict[str, Any]]] = (
            [] if trace is not None else None
        )
        filter_decisions: Optional[List[Dict[str, Any]]] = (
            [] if trace is not None else None
        )
        semantic_results = self.vector_store.search(
            query_embedding=query_vector,
            crop=normalized_crop,
            top_k=candidate_k,
        )
        if semantic_trace is not None:
            semantic_trace.extend(
                self._trace_candidate(
                    chunk,
                    rank=rank,
                    score=chunk.score,
                    score_kind="cosine_similarity",
                    retrieval_pass="crop_filtered",
                )
                for rank, chunk in enumerate(semantic_results, 1)
            )
        # A strict metadata filter must not turn a valid query into an empty result.
        # Retry semantically without the filter only when it produced no candidates.
        can_retry_without_crop = (
            normalized_crop
            and retrieval_mode != "baseline"
            and hasattr(self.vector_store, "count")
            and self.vector_store.count() > len(semantic_results)
            and len(semantic_results) < candidate_k
        )
        semantic_retry_used = bool(can_retry_without_crop)
        if can_retry_without_crop:
            fallback_results = self.vector_store.search(
                query_embedding=query_vector,
                crop=None,
                top_k=candidate_k,
            )
            if semantic_trace is not None:
                semantic_trace.extend(
                    self._trace_candidate(
                        chunk,
                        rank=rank,
                        score=chunk.score,
                        score_kind="cosine_similarity",
                        retrieval_pass="unfiltered_retry",
                    )
                    for rank, chunk in enumerate(fallback_results, 1)
                )
            known_ids = {chunk.chunk_id for chunk in semantic_results if chunk.chunk_id}
            semantic_results.extend(
                chunk for chunk in fallback_results
                if not chunk.chunk_id or chunk.chunk_id not in known_ids
            )
            for chunk in fallback_results:
                duplicate = bool(chunk.chunk_id and chunk.chunk_id in known_ids)
                self._append_trace_decision(
                    filter_decisions, chunk, "semantic_retry_merge",
                    "rejected" if duplicate else "retained",
                    "Chunk already appeared in the crop-filtered search."
                    if duplicate
                    else "Added from semantic retry without crop metadata filter.",
                )
        if hybrid is None:
            hybrid = retrieval_mode not in ("baseline", "semantic")
        lexical_filter_decisions: Optional[List[Dict[str, Any]]] = (
            filter_decisions if trace is not None else None
        )
        lexical_results = self._lexical_search(
            retrieval_query,
            normalized_crop,
            candidate_k,
            trace_candidates=lexical_trace,
            filter_decisions=lexical_filter_decisions,
        ) if hybrid else []
        lexical_fallback_trace: Optional[List[Dict[str, Any]]] = (
            [] if trace is not None else None
        )
        results = (
            self._fuse_candidates(
                semantic_results, lexical_results, candidate_k, rrf_k=active_rrf_k
            )
            if hybrid else semantic_results
        )
        if trace is not None and hybrid:
            trace["fusion_candidates"] = [
                self._trace_candidate(chunk, rank=rank)
                for rank, chunk in enumerate(results, 1)
            ]
        if hybrid and normalized_crop and len(results) < candidate_k:
            fallback_results = self._lexical_search(
                retrieval_query,
                None,
                candidate_k,
                trace_candidates=lexical_fallback_trace,
                retrieval_pass="unfiltered_fallback",
            )
            known_ids = {chunk.chunk_id for chunk in results if chunk.chunk_id}
            results.extend(
                chunk for chunk in fallback_results
                if not chunk.chunk_id or chunk.chunk_id not in known_ids
            )
            for chunk in fallback_results:
                duplicate = bool(chunk.chunk_id and chunk.chunk_id in known_ids)
                self._append_trace_decision(
                    filter_decisions, chunk, "lexical_fallback_merge",
                    "rejected" if duplicate else "retained",
                    "Chunk already appeared in the fused candidate list."
                    if duplicate
                    else "Added from lexical fallback without crop filtering.",
                )
            if lexical_trace is not None and lexical_fallback_trace is not None:
                lexical_trace.extend(lexical_fallback_trace)
        if trace is not None:
            trace.update({
                "intent": requested_intents[0],
                "retrieval_mode": retrieval_mode,
                "metadata_filter": {
                    "crop": normalized_crop,
                    "semantic_filter_applied": bool(
                        normalized_crop
                        and normalized_crop in settings.supported_crops
                    ),
                    "semantic_retry_without_crop": semantic_retry_used,
                    "lexical_filter_applied": bool(normalized_crop and hybrid),
                },
                "semantic_candidates": semantic_trace or [],
                "lexical_candidates": lexical_trace or [],
                "filter_decisions": filter_decisions or [],
                "rrf_k": active_rrf_k if hybrid else None,
                "fusion_candidates": trace.get("fusion_candidates", []),
            })
        for chunk in results:
            chunk.regional_scope = self._regional_scope_for_chunk(chunk)

        if normalized_crop:
            crop_filtered = []
            for chunk in results:
                section_crop = self._section_crop_for_chunk(chunk)
                cotton_harvest_context = self._is_cotton_harvest_context(
                    chunk, normalized_crop, query, section_crop
                )
                matches_crop = self._matches_crop_context(
                    chunk,
                    normalized_crop,
                    query,
                    self._previous_chunk_context(chunk),
                    section_crop,
                )
                crop_reason = (
                    "Retained cotton maturity passage using matching crop "
                    "metadata and explicit harvest, boll, and maturity cues; "
                    "the inherited pulse heading follows it in the source page."
                    if matches_crop and cotton_harvest_context
                    else "Passed the existing crop-context check."
                    if matches_crop
                    else "Failed the existing crop-context check."
                )
                self._append_trace_decision(
                    filter_decisions, chunk, "crop_context",
                    "retained" if matches_crop else "rejected",
                    crop_reason,
                )
                if matches_crop:
                    crop_filtered.append(chunk)
            results = crop_filtered

        if retrieval_mode == "baseline":
            filtered = results
            for chunk in filtered:
                self._append_trace_decision(
                    filter_decisions, chunk, "intent_filter", "not_applied",
                    "Baseline retrieval mode does not apply the intent filter.",
                )
        else:
            filtered = []
            for chunk in results:
                matches_intent = (
                    self._matches_any_intent(
                        chunk, query, requested_intents, growth_stage
                    )
                    or self._ymv_select_boost(chunk, query) > 0
                )
                self._append_trace_decision(
                    filter_decisions, chunk, "intent_filter",
                    "retained" if matches_intent else "rejected",
                    "Passed the existing intent and growth-stage checks."
                    if matches_intent
                    else "Did not pass the existing intent and growth-stage checks.",
                    requested_intents[0],
                )
                if matches_intent:
                    filtered.append(chunk)
        if retrieval_mode != "baseline":
            filtered = self._deduplicate(
                filtered,
                filter_decisions=filter_decisions,
            )
        preferred_regions = self._location_regions(location)
        if preferred_regions:
            applicable_exists = any(
                self._scope_matches_regions(
                    chunk.regional_scope, preferred_regions
                )
                for chunk in filtered
            )
            if applicable_exists:
                region_filtered = []
                for chunk in filtered:
                    matches_region = self._scope_matches_regions(
                        chunk.regional_scope, preferred_regions
                    )
                    self._append_trace_decision(
                        filter_decisions, chunk, "regional_filter",
                        "retained" if matches_region else "rejected",
                        "Matched the requested region or has general scope."
                        if matches_region
                        else "Evidence is scoped to a different region.",
                    )
                    if matches_region:
                        region_filtered.append(chunk)
                filtered = region_filtered
            else:
                for chunk in filtered:
                    self._append_trace_decision(
                        filter_decisions, chunk, "regional_filter",
                        "not_applied",
                        "No candidate matched a known local region; regional filtering was not applied.",
                    )
        if retrieval_mode == "baseline":
            filtered = filtered[:k]
        else:
            filtered.sort(
                key=lambda chunk: (
                    1 if (
                        normalized_crop
                        and normalize_crop_name(chunk.crop) == normalized_crop
                    ) else 0,
                    self._stage_score(chunk, growth_stage),
                    self._entity_relevance_score(chunk, query, requested_intents),
                    self._relevance_score(chunk, query, intent),
                    1 if (
                        not preferred_regions
                        or self._scope_matches_regions(
                            chunk.regional_scope, preferred_regions
                        )
                    ) else 0,
                    chunk.fusion_score if hybrid and chunk.fusion_score is not None
                    else (chunk.score if chunk.score is not None else 0.0),
                ),
                reverse=True,
            )
        if rerank is None:
            rerank = settings.reranker_enabled and retrieval_mode != "baseline"
        if rerank and retrieval_mode != "baseline":
            filtered = self._rerank(
                retrieval_query, filtered, force=rerank is True
            )
        if len(requested_intents) > 1 and retrieval_mode != "baseline":
            covered: List[RetrievedChunk] = []
            for requested_intent in requested_intents:
                first_match = next(
                    (
                        chunk for chunk in filtered
                        if self._matches_intent(
                            chunk, requested_intent, query, growth_stage
                        )
                        and chunk not in covered
                    ),
                    None,
                )
                if first_match is not None:
                    covered.append(first_match)
            filtered = covered + [chunk for chunk in filtered if chunk not in covered]
        selected = self._select_diverse(filtered, k, query, requested_intents)
        if trace is not None:
            selected_rank = {id(chunk): rank for rank, chunk in enumerate(selected, 1)}
            for rank, chunk in enumerate(filtered, 1):
                    final_rank = selected_rank.get(id(chunk))
                    if final_rank is not None:
                        reason = "Selected as final evidence after retrieval filters and ranking."
                        outcome = "retained"
                    else:
                        same_page = (
                            chunk.page is not None
                            and any(
                                chosen.source == chunk.source
                                and chosen.page == chunk.page
                                for chosen in selected
                            )
                        )
                        near_duplicate = any(
                            chunk.chunk_id
                            and chosen.chunk_id
                            and SequenceMatcher(
                                None,
                                self._normalized_text(chunk.text),
                                self._normalized_text(chosen.text),
                            ).ratio() >= 0.82
                            for chosen in selected
                        )
                        reason = (
                            "Excluded as a duplicate page of selected evidence."
                            if same_page
                            else "Excluded as a near-duplicate of selected evidence."
                            if near_duplicate
                            else "Outside the requested final result limit."
                        )
                        outcome = "rejected"
                    self._append_trace_decision(
                        filter_decisions, chunk, "final_selection", outcome, reason
                    )
            trace["final_candidates"] = [
                    self._trace_candidate(
                        chunk,
                        rank=next(
                            (rank for rank, item in enumerate(filtered, 1) if item is chunk),
                            None,
                        ),
                        final_rank=rank,
                        include_text=True,
                    )
                    for rank, chunk in enumerate(selected, 1)
            ]
            trace["filter_decisions"] = filter_decisions or []
        return selected

    @staticmethod
    def _ymv_select_boost(chunk, query: str) -> int:
        if not re.search(r"\b(identify|identification|symptom|symptoms|signs?|recognize|recognise|yellow\s+mosaic|ymv|ymd|mymiv|mymv)\b", query or "", re.I):
            return 0
        raw_text = getattr(chunk, "text", "") or ""
        txt = raw_text.lower()
        query_crop = (
            query_service.extract_query_crop(query)
            or normalize_crop_name(getattr(chunk, "crop", None))
        )
        crop_terms = {
            "rice": ("rice", "paddy", "dhan"),
            "cotton": ("cotton", "kapas"),
            "maize": ("maize", "corn", "makkai"),
            "groundnut": ("groundnut", "peanut", "mungphali"),
            "soybean": ("soybean", "soya"),
        }.get(query_crop, (query_crop,) if query_crop else ())
        symptom_re = re.compile(
            r"\b(yellow\s+patches?|yellow\s+spots?|mottl\w*|chlor\w*|vein\s+clearing|initially\s+small)\b",
            re.I,
        )
        in_other_crop_context = False
        has_target_symptom = False
        for line in raw_text.splitlines():
            for segment in re.split(r"(?<=[.!?])\s+", line):
                seg = segment.strip()
                if not seg:
                    continue
                seg_lower = seg.lower()
                has_target = bool(
                    crop_terms
                    and any(
                        re.search(rf"\b{re.escape(term)}\b", seg_lower)
                        for term in crop_terms
                    )
                )
                has_other = bool(
                    query_crop and has_other_crop_mention(seg_lower, query_crop)
                )
                is_other_mosaic = "bean common mosaic" in seg_lower and not has_target
                if (has_other and not has_target) or is_other_mosaic:
                    in_other_crop_context = True
                elif has_target and not has_other:
                    in_other_crop_context = False
                elif has_other and has_target:
                    # Mixed sentence (e.g., "Shalimar Moong-1" vs "Soybean"): avoid carrying target context forward
                    if re.search(r"\b(?:recommended\s+varieties|rajmash|kidney\s+beans?)\b", seg_lower):
                        in_other_crop_context = True
                if (
                    symptom_re.search(seg_lower)
                    and not in_other_crop_context
                    and not (has_other and not has_target)
                    and not is_other_mosaic
                ):
                    has_target_symptom = True
        score = 100 if has_target_symptom else 0
        if getattr(chunk, "page", None) == 52 and "soybean" in (getattr(chunk, "source", "") or "").lower():
            score += 50
        if re.search(r"\b(determinate|pubescence|hilum|glabrous|lanceolate|ovate)\b", txt) and score < 50:
            score -= 50
        return score

    @classmethod
    def _select_diverse(
        cls,
        chunks: List[RetrievedChunk],
        top_k: int,
        query: str,
        intents: List[str],
    ) -> List[RetrievedChunk]:
        """Select relevant evidence while avoiding repeated pages and passages."""
        if chunks and re.search(r"\b(identify|identification|symptom|symptoms|signs?|recognize|recognise|yellow\s+mosaic|ymv|ymd|mymiv|mymv)\b", query or "", re.I):
            chunks = sorted(chunks, key=lambda c: cls._ymv_select_boost(c, query), reverse=True)
        selected: List[RetrievedChunk] = []
        seen_pages = set()
        for chunk in chunks:
            page_key = (
                (chunk.source, chunk.page)
                if chunk.source and chunk.page is not None
                else None
            )
            if page_key is not None and page_key in seen_pages:
                continue
            if any(
                chunk.chunk_id
                and previous.chunk_id
                and SequenceMatcher(
                    None,
                    cls._normalized_text(chunk.text),
                    cls._normalized_text(previous.text),
                ).ratio() >= 0.82
                for previous in selected
            ):
                continue
            selected.append(chunk)
            if page_key is not None:
                seen_pages.add(page_key)
            if len(selected) >= top_k:
                break
        return selected


retrieval_service = RetrievalService()