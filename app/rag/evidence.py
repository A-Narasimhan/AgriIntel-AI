"""
Deterministic evidence validation for retrieved agricultural chunks (Phase 4).

Checks before generating an advisory that retrieved passages actually support:
1. Substantive text length (rejects tiny noise fragments).
2. Target crop match (metadata crop matches AND text is not contaminated by another
   crop or non-target sector without mentioning the target crop).
3. Intent-specific relevance (disease, pest, irrigation, nutrient_management,
   weed, cultivation, harvesting, weather, or query-term overlap for general).
4. Overall grounding requirement: at least one validated chunk must explicitly
   mention the target crop; otherwise evidence is treated as insufficient.

Does not modify ChromaDB vectors or BM25/RRF retrieval logic.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import re

from app.core.schemas import RetrievedChunk
from app.rag.metadata import normalize_crop_name

MIN_EVIDENCE_CHARS = 40

# Crop patterns (aligned with app/services/query_service.py plus botanical/key terms)
CROP_TEXT_PATTERNS: Dict[str, re.Pattern] = {
    "rice": re.compile(r"\b(rice|paddy|dhan|oryza)\b", re.I),
    "cotton": re.compile(r"\b(cotton|kapas|patti|gossypium|bt cotton|bollworm)\b", re.I),
    "maize": re.compile(r"\b(maize|corn|makkai?|zea mays|fall armyworm)\b", re.I),
    "groundnut": re.compile(r"\b(groundnut|peanut|mungphali|arachis|tikka|pegging)\b", re.I),
    "soybean": re.compile(r"\b(soybeans?|soya|glycine max)\b", re.I),
}

# Non-target crops, sectors, and strong cross-crop markers found in mixed PDFs
NON_TARGET_MARKERS_RE = re.compile(
    r"\b(moong|mung|blackgram|greengram|urad|pigeonpea|tur|arhar|chickpea|gram|"
    r"wheat|millet|sorghum|bajra|jowar|ragi|barley|mustard|sesame|castor|"
    r"sugarcane|jute|banana|coconut|mango|apple|grape|cassava|yam|radish|"
    r"potato|tomato|onion|brinjal|chilli|turmeric|ginger|fisheries|aquaculture|"
    r"pond|poultry|broiler|dairy|cattle|buffalo|goat|sheep|pig|swine|panicle|"
    r"podding)\b",
    re.I,
)

# Intent-specific supporting evidence patterns
INTENT_EVIDENCE_PATTERNS: Dict[str, re.Pattern] = {
    "pest": re.compile(
        r"\b(pests?|insects?|bollworms?|armyworms?|borers?|whitefl(?:y|ies)|aphids?|"
        r"caterpillars?|thrips?|jassids?|planthoppers?|infest(?:ed|ation)?|pheromone|"
        r"etl|economic threshold|spinosad|chlorantraniliprole|emamectin|semiloopers?|"
        r"defoliators?|sucking|moths?|larva[e]?|beetles?|mites?|bruchids?|leaf\s*miner|"
        r"insecticides?|neem|spray(?:ing)?|ipm)\b",
        re.I,
    ),
    "disease": re.compile(
        r"\b(diseases?|fung(?:us|al|icides?)|blights?|blasts?|rots?|rusts?|spots?|"
        r"mosaics?|wilts?|mildews?|yellow(?:ing)?|leaf\s*curl|tikka|virus(?:es)?|"
        r"bacteri(?:a|al)|pathogens?|symptoms?|tricyclazole|mancozeb|carbendazim|"
        r"tebuconazole|trichoderma|chlorothalonil|aspergillus|cercospora|vector)\b",
        re.I,
    ),
    "irrigation": re.compile(
        r"\b(irrigat(?:e|ed|ion|ing)|water(?:ing|logging| stress)?|drought|moisture|"
        r"drip|flood(?:ing)?|wetting|drying|awd|drainage|sprinkler|dry spell|rainfed)\b",
        re.I,
    ),
    "nutrient_management": re.compile(
        r"\b(fertiliz(?:er|ers|ation)|nutrients?|urea|npk|dap|potash|zinc|gypsum|"
        r"nitrogen|phosphor(?:us|ous)|potassi(?:um)?|compost|manure|micronutrients?|"
        r"deficienc(?:y|ies)|foliar|kno\s*3?|calcium|basal|top\s*dress(?:ing)?)\b",
        re.I,
    ),
    "weed": re.compile(
        r"\b(weeds?|weeding|herbicides?|weedicides?|pretilachlor|imazethapyr|"
        r"diclosulam|pendimethalin|intercultur(?:e|al)|mulch(?:ing)?|pre-emergence|"
        r"post-emergence)\b",
        re.I,
    ),
    "cultivation": re.compile(
        r"\b(sow(?:ing|n)?|seed(?:s| rate| treatment)?|variet(?:y|ies)|hybrids?|"
        r"spacing|transplant(?:ing|ed)?|nursery|land prep(?:aration)?|broad bed|bbf|"
        r"ridge|furrow|hdps|planting|germinat(?:e|ion)|row|gap-filling)\b",
        re.I,
    ),
    "harvesting": re.compile(
        r"\b(harvest(?:ing|ed)?|pick(?:ing|ed)?|matur(?:e|ity|ed)|yield|storag(?:e)?|"
        r"thresh(?:ing)?|ginning|bales?|boll\s*burst(?:ing)?|drying|moisture content|"
        r"post-harvest)\b",
        re.I,
    ),
    "weather": re.compile(
        r"\b(rain(?:fall|y|fed)?|temperature|frost|weather|heat\s*wave|humid(?:ity)?|"
        r"monsoon|dry spell|storm|wind|climate|forecast|advisory)\b",
        re.I,
    ),
}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "i", "in", "is", "it", "my", "of", "on", "or", "should",
    "the", "this", "to", "what", "when", "where", "which", "who", "why", "with",
    "crop", "crops", "field", "fields", "plant", "plants", "manage", "management",
    "control", "measure", "measures", "practice", "practices", "recommended",
    "recommendation", "recommendations", "guide", "advisory",
}

CONTENT_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")


@dataclass
class EvidenceValidationResult:
    """Result of validating retrieved chunks against crop and intent constraints."""

    is_valid: bool
    valid_chunks: List[RetrievedChunk] = field(default_factory=list)
    rejected_chunks: List[Dict[str, Any]] = field(default_factory=list)
    reason: str = ""
    checks: Dict[str, Any] = field(default_factory=dict)


def _extract_query_terms(query: str, target_crop: Optional[str]) -> List[str]:
    """Extract informative lowercase content terms from the query (excluding stopwords/crop)."""
    terms = CONTENT_TOKEN_RE.findall((query or "").lower())
    crop_pat = CROP_TEXT_PATTERNS.get(target_crop) if target_crop else None
    filtered: List[str] = []
    for t in terms:
        if t in STOPWORDS:
            continue
        if crop_pat and crop_pat.fullmatch(t):
            continue
        if t not in filtered:
            filtered.append(t)
    return filtered


def validate_evidence(
    chunks: List[RetrievedChunk],
    query: str,
    crop: str,
    intent: str = "general",
    crop_stage: Optional[str] = None,
    min_chars: int = MIN_EVIDENCE_CHARS,
) -> EvidenceValidationResult:
    """
    Strictly validate retrieved chunks against target crop and query intent.

    Per-chunk checks:
      - Non-empty and length >= min_chars
      - Metadata crop matches requested crop
      - Text is not other-crop/non-target-domain only (cross-crop contamination)
      - Text matches intent-specific evidence keywords (when intent != 'general')
      - For 'general' intent, text shares at least one informative query term

    Overall check:
      - At least one validated chunk must survive AND explicitly mention the target crop.
    """
    target_crop = normalize_crop_name(crop) or (crop or "").strip().lower()
    active_intent = (intent or "general").strip().lower()

    if not chunks:
        return EvidenceValidationResult(
            is_valid=False,
            reason=f"No evidence chunks retrieved for {target_crop.capitalize()}.",
            checks={
                "total_received": 0,
                "valid_count": 0,
                "rejected_count": 0,
                "target_crop": target_crop,
                "intent": active_intent,
                "own_crop_mention_present": False,
            },
        )

    own_crop_pat = CROP_TEXT_PATTERNS.get(target_crop)
    intent_pat = INTENT_EVIDENCE_PATTERNS.get(active_intent)
    query_terms = _extract_query_terms(query, target_crop)

    valid_chunks: List[RetrievedChunk] = []
    rejected_chunks: List[Dict[str, Any]] = []
    own_crop_mention_present = False

    for chunk in chunks:
        text = (chunk.text or "").strip()
        chunk_crop = normalize_crop_name(chunk.crop) or (chunk.crop or "").strip().lower()
        reasons: List[str] = []

        # 1. Substantive length
        if len(text) < min_chars:
            reasons.append(f"chunk_too_short ({len(text)} < {min_chars} chars)")

        # 2. Metadata crop check
        if chunk_crop != target_crop:
            reasons.append(f"metadata_crop_mismatch (got '{chunk_crop}', expected '{target_crop}')")

        # 3. Text-level cross-crop / non-target contamination check
        mentions_own_crop = bool(own_crop_pat.search(text)) if own_crop_pat else False
        other_crops_found = [
            oc for oc, pat in CROP_TEXT_PATTERNS.items()
            if oc != target_crop and pat.search(text)
        ]
        non_target_found = bool(NON_TARGET_MARKERS_RE.search(text))

        if not mentions_own_crop and (other_crops_found or non_target_found):
            marker = ", ".join(other_crops_found) if other_crops_found else "non_target_crop_or_sector"
            reasons.append(f"unrelated_crop_or_domain_content ({marker})")

        # 4. Intent-specific evidence check
        if intent_pat is not None:
            if not intent_pat.search(text):
                reasons.append(f"intent_mismatch (no '{active_intent}' evidence terms)")
        elif query_terms:
            lower_text = text.lower()
            if not any(term in lower_text for term in query_terms):
                reasons.append("insufficient_query_term_overlap")

        if reasons:
            rejected_chunks.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source,
                    "page": chunk.page,
                    "crop": chunk.crop,
                    "reasons": reasons,
                }
            )
            continue

        valid_chunks.append(chunk)
        if mentions_own_crop:
            own_crop_mention_present = True

    # Overall grounding requires >=1 valid chunk AND at least one explicitly mentioning the target crop
    if not valid_chunks:
        return EvidenceValidationResult(
            is_valid=False,
            valid_chunks=[],
            rejected_chunks=rejected_chunks,
            reason=(
                f"Retrieved passages did not contain sufficient verified {active_intent.replace('_', ' ')} "
                f"evidence for {target_crop.capitalize()}."
            ),
            checks={
                "total_received": len(chunks),
                "valid_count": 0,
                "rejected_count": len(rejected_chunks),
                "target_crop": target_crop,
                "intent": active_intent,
                "crop_stage": crop_stage,
                "own_crop_mention_present": False,
            },
        )

    if own_crop_pat is not None and not own_crop_mention_present:
        return EvidenceValidationResult(
            is_valid=False,
            valid_chunks=[],
            rejected_chunks=rejected_chunks
            + [
                {
                    "chunk_id": c.chunk_id,
                    "source": c.source,
                    "page": c.page,
                    "crop": c.crop,
                    "reasons": [f"no_explicit_target_crop_mention ('{target_crop}')"],
                }
                for c in valid_chunks
            ],
            reason=(
                f"Retrieved passages matched '{active_intent.replace('_', ' ')}' terms but did not "
                f"explicitly confirm applicability to {target_crop.capitalize()}."
            ),
            checks={
                "total_received": len(chunks),
                "valid_count": 0,
                "rejected_count": len(chunks),
                "target_crop": target_crop,
                "intent": active_intent,
                "crop_stage": crop_stage,
                "own_crop_mention_present": False,
            },
        )

    return EvidenceValidationResult(
        is_valid=True,
        valid_chunks=valid_chunks,
        rejected_chunks=rejected_chunks,
        reason="Evidence validated against target crop and query intent.",
        checks={
            "total_received": len(chunks),
            "valid_count": len(valid_chunks),
            "rejected_count": len(rejected_chunks),
            "target_crop": target_crop,
            "intent": active_intent,
            "crop_stage": crop_stage,
            "own_crop_mention_present": own_crop_mention_present,
        },
    )
