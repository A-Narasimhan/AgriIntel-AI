"""
Deterministic evidence validation for retrieved agricultural chunks (Phase 4).

Checks before generating an advisory that retrieved passages actually support:
1. Substantive text length (rejects tiny noise fragments).
2. Not obvious boilerplate or table-of-contents entries (e.g., FOREWORD,
   INTRODUCTION, dotted TOC leaders like '.... 19').
3. Target crop match (metadata crop matches AND text is not contaminated by another
   crop or non-target sector without mentioning the target crop; mixed-crop chunks
   must contain target-crop mention and supporting evidence in the same local context).
4. Intent-specific relevance (disease, pest, irrigation, nutrient_management,
   weed, cultivation, harvesting, weather, or query-term overlap for general).
   For irrigation intent, incidental spray-dilution / post-irrigation herbicide
   water phrasing alone does not qualify as irrigation evidence.
5. Query-specific term/synonym overlap (even when intent != 'general') so broad
   intent keywords alone cannot pass unrelated passages.
6. Overall grounding requirement: at least one validated chunk must explicitly
   mention the target crop; otherwise evidence is treated as insufficient.

Does not modify ChromaDB vectors or retrieval service interfaces.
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

# Actual crop-name aliases only (for stripping crop names from query terms without
# accidentally stripping pest/disease/stage terms like 'tikka' or 'bollworm')
CROP_NAME_ONLY_PATTERNS: Dict[str, re.Pattern] = {
    "rice": re.compile(r"\b(rice|paddy|dhan|oryza)\b", re.I),
    "cotton": re.compile(r"\b(cotton|kapas|patti|gossypium)\b", re.I),
    "maize": re.compile(r"\b(maize|corn|makkai?)\b", re.I),
    "groundnut": re.compile(r"\b(groundnut|peanut|mungphali|arachis)\b", re.I),
    "soybean": re.compile(r"\b(soybeans?|soya|glycine)\b", re.I),
}

# Standalone canonical crop headings (e.g., '\nCotton\n' or '. Cotton\n' after prior section)
STANDALONE_CROP_HEADING_PATTERNS: Dict[str, re.Pattern] = {
    "rice": re.compile(r"(?:^|\n|(?<=[.!?])[ \t]+)[ \t]*(?:rice|paddy)[ \t]*(?=\n)", re.I),
    "cotton": re.compile(r"(?:^|\n|(?<=[.!?])[ \t]+)[ \t]*(?:cotton|bt\s+cotton)[ \t]*(?=\n)", re.I),
    "maize": re.compile(r"(?:^|\n|(?<=[.!?])[ \t]+)[ \t]*(?:maize|corn)[ \t]*(?=\n)", re.I),
    "groundnut": re.compile(r"(?:^|\n|(?<=[.!?])[ \t]+)[ \t]*(?:groundnut|peanut)[ \t]*(?=\n)", re.I),
    "soybean": re.compile(r"(?:^|\n|(?<=[.!?])[ \t]+)[ \t]*(?:soybeans?|soya)[ \t]*(?=\n)", re.I),
}

# Non-target crops, sectors, and strong cross-crop markers found in mixed PDFs
NON_TARGET_MARKERS_RE = re.compile(
    r"\b(moong|mung|black\s*gram|green\s*gram|urad|pigeonpea|tur|arhar|chickpea|gram|"
    r"cowpea|lentil|safflower|wheat|millet|sorghum|bajra|jowar|ragi|barley|mustard|"
    r"sesame|castor|sugarcane|jute|banana|coconut|citrus|mango|apple|grape|cassava|"
    r"yam|radish|potato|tomato|onion|brinjal|chilli|turmeric|ginger|fisheries|"
    r"aquaculture|fingerlings?|pond|poultry|broiler|dairy|cattle|buffalo|goat|"
    r"sheep|pig|swine|panicle|podding)\b",
    re.I,
)

# Obvious non-actionable boilerplate / TOC patterns
TOC_DOTTED_LEADER_RE = re.compile(r"\.{4,}\s*\d+\b")
BOILERPLATE_HEADER_RE = re.compile(r"^\s*(?:FOREWORD|INTRODUCTION|TABLE OF CONTENTS|CONTENTS|LIST OF FIGURES)\b")

# Incidental spray-dilution / herbicide timing patterns that must not count alone as irrigation evidence
SPRAY_WATER_ONLY_RE = re.compile(
    r"\bin\s+\d+(?:\.\d+)?\s*(?:lit(?:re|er)s?|l)\s+of\s+water\b"
    r"|\bper\s+lit(?:re|er)\s+of\s+water\b"
    r"|@\s*[\d.]+\s*(?:ml|g)\s*/\s*l\b",
    re.I,
)
HERBICIDE_CONTEXT_RE = re.compile(
    r"\b(herbicides?|weedicides?|stomp|hitweed|pendimethalin|pretilachlor|"
    r"imazethapyr|diclosulam|pre-emergence|post-emergence|broadleaf weeds?)\b",
    re.I,
)
AFTER_IRRIGATION_TIMING_RE = re.compile(
    r"\bafter\s+(?:[\w\u03d0]+\s+)?irrigation\b",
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

# Equivalent terminology / synonym groups so valid passages are not rejected on exact wording
QUERY_TERM_SYNONYMS: Dict[str, List[str]] = {
    "tikka": ["tikka", "cercospora", "leaf spot", "leaf spots"],
    "cercospora": ["cercospora", "tikka", "leaf spot"],
    "mosaic": ["mosaic", "ymv", "yellow mosaic", "mottling"],
    "yellow": ["yellow", "yellowing", "ymv", "yellow mosaic"],
    "virus": ["virus", "viral", "ymv", "clcv", "bemisia", "whitefly", "white\u03d0ly", "vector"],
    "armyworm": ["armyworm", "faw", "spodoptera", "frugiperda"],
    "fall": ["fall armyworm", "faw", "spodoptera"],
    "bollworm": ["bollworm", "bollworms", "pbw", "pectinophora", "helicoverpa"],
    "blast": ["blast", "magnaporthe", "pyricularia", "leaf blast", "neck blast", "collar blast"],
    "blight": ["blight", "blights", "turcicum", "exserohilum", "rhizoctonia", "bacterial blight"],
    "rot": ["rot", "rots", "rotting", "collar rot", "stem rot", "root rot"],
    "harvest": ["harvest", "harvesting", "harvested", "pick", "picking", "boll burst", "mature bolls", "maturity"],
    "harvesting": ["harvest", "harvesting", "harvested", "pick", "picking", "boll burst", "mature bolls", "maturity"],
    "harvested": ["harvest", "harvesting", "harvested", "pick", "picking", "boll burst", "mature bolls", "maturity"],
    "picking": ["pick", "picking", "harvest", "harvesting", "boll burst"],
    "fertilizer": ["fertilizer", "fertilizers", "nutrient", "npk", "urea", "dap", "potash", "gypsum", "zinc"],
    "gypsum": ["gypsum", "calcium sulphate", "calcium"],
    "awd": ["awd", "alternate wetting and drying", "wetting"],
    "bbf": ["bbf", "broad bed furrow", "ridge and furrow"],
}

# Short abbreviations that must match on word boundaries to avoid substring false positives
SHORT_TERM_BOUNDARY_RE_CACHE: Dict[str, re.Pattern] = {}

GENERIC_INTENT_WORDS = {
    "disease", "diseases", "pest", "pests", "insect", "insects",
    "irrigation", "irrigate", "water", "watering", "nutrient", "nutrients",
    "fertilizer", "fertilizers", "weed", "weeds", "weeding", "cultivation",
    "weather", "stage", "stages", "critical", "condition", "conditions",
    "limited", "schedule", "dry", "spell", "spells", "during", "best",
    "control", "prevent", "symptoms", "treatment", "spray", "protocol",
}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "for", "from", "get", "good", "have",
    "has", "had", "how", "i", "into", "is", "it", "its", "may", "might", "more",
    "most", "my", "need", "obtain", "of", "on", "or", "should", "some", "such",
    "than", "that", "the", "their", "them", "they", "this", "those", "to",
    "under", "use", "used", "using", "very", "well", "what", "when", "where",
    "which", "who", "why", "will", "with", "would",
    "affect", "affected", "affecting", "common", "identify", "identified",
    "crop", "crops", "field", "fields", "plant", "plants", "manage", "managed",
    "management", "control", "measure", "measures", "practice", "practices",
    "recommended", "recommendation", "recommendations", "guide", "advisory",
}

CONTENT_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")
SEGMENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")


@dataclass
class EvidenceValidationResult:
    """Result of validating retrieved chunks against crop and intent constraints."""

    is_valid: bool
    valid_chunks: List[RetrievedChunk] = field(default_factory=list)
    rejected_chunks: List[Dict[str, Any]] = field(default_factory=list)
    reason: str = ""
    checks: Dict[str, Any] = field(default_factory=dict)


def _is_boilerplate_or_toc(text: str) -> Optional[str]:
    """Return rejection reason if text is obvious TOC or non-actionable boilerplate."""
    if TOC_DOTTED_LEADER_RE.search(text):
        return "table_of_contents_boilerplate"
    if BOILERPLATE_HEADER_RE.match(text):
        return "non_actionable_boilerplate_header"
    return None


def _slice_from_target_crop_heading(text: str, target_crop: str) -> str:
    """
    When leading text from an earlier section appears before a standalone heading
    line matching the requested crop (e.g., 'stages. Cotton\\n'), return the text
    from that heading onward for intent and query-specific evidence checks.
    """
    pat = STANDALONE_CROP_HEADING_PATTERNS.get(target_crop)
    if pat is None:
        return text
    match = pat.search(text)
    if match and match.start() > 0:
        return text[match.start():].lstrip(" \t\n")
    return text


def _has_irrigation_evidence(text: str) -> bool:
    """
    Check for substantive irrigation evidence after stripping incidental spray-dilution
    water references and post-irrigation herbicide timing phrases.
    """
    cleaned = SPRAY_WATER_ONLY_RE.sub(" ", text)
    if HERBICIDE_CONTEXT_RE.search(text):
        cleaned = AFTER_IRRIGATION_TIMING_RE.sub(" ", cleaned)
    return bool(INTENT_EVIDENCE_PATTERNS["irrigation"].search(cleaned))


def _extract_query_terms(query: str, target_crop: Optional[str]) -> List[str]:
    """Extract informative lowercase content terms from the query (excluding stopwords/crop)."""
    terms = CONTENT_TOKEN_RE.findall((query or "").lower())
    crop_pat = CROP_NAME_ONLY_PATTERNS.get(target_crop) if target_crop else None
    filtered: List[str] = []
    for t in terms:
        if t in STOPWORDS:
            continue
        if crop_pat and crop_pat.fullmatch(t):
            continue
        if t not in filtered:
            filtered.append(t)
    return filtered


def _extract_specific_query_terms(query_terms: List[str], intent: str) -> List[str]:
    """
    Return query terms that represent specific topics/entities beyond broad intent words.
    For 'harvesting' intent, keep harvesting/picking terms as specific requirements so
    unrelated 'yield'/'storage' hits do not crowd out genuine harvesting evidence.
    """
    specific = [t for t in query_terms if t not in GENERIC_INTENT_WORDS]
    if intent == "harvesting":
        for t in query_terms:
            if t in ("harvest", "harvesting", "harvested", "picking", "pick") and t not in specific:
                specific.append(t)
    return specific


def _term_matches_text(term: str, lower_text: str) -> bool:
    """Match a term or any configured synonym against lowercased text."""
    normalized_text = " ".join(lower_text.split())
    candidates = QUERY_TERM_SYNONYMS.get(term, [term])
    for cand in candidates:
        c = " ".join(cand.lower().split())
        if len(c) <= 4 and " " not in c:
            pat = SHORT_TERM_BOUNDARY_RE_CACHE.get(c)
            if pat is None:
                pat = re.compile(rf"\b{re.escape(c)}\b", re.I)
                SHORT_TERM_BOUNDARY_RE_CACHE[c] = pat
            if pat.search(lower_text):
                return True
        elif c in (normalized_text if " " in c else lower_text):
            return True
    return False


def _has_local_target_crop_context(
    text: str,
    target_crop: str,
    own_crop_pat: re.Pattern,
    intent: str,
    intent_pat: Optional[re.Pattern],
    specific_terms: List[str],
) -> bool:
    """
    For mixed-crop chunks containing other-crop or non-target markers, verify that
    at least one local segment (or adjacent pair) pairs the target crop with the
    supporting intent/query evidence.
    """
    segments = [s.strip() for s in SEGMENT_SPLIT_RE.split(text) if s.strip()]
    if not segments:
        return False

    windows: List[str] = []
    for i in range(len(segments)):
        windows.append(segments[i])
        if i + 1 < len(segments):
            nxt = segments[i + 1]
            # Do not bridge across a sentence that introduces another crop or non-target domain
            nxt_has_other_crop = any(
                oc != target_crop and pat.search(nxt)
                for oc, pat in CROP_TEXT_PATTERNS.items()
            )
            nxt_has_non_target = bool(NON_TARGET_MARKERS_RE.search(nxt))
            if not nxt_has_other_crop and not nxt_has_non_target:
                windows.append(f"{segments[i]} {nxt}")

    for win in windows:
        if not own_crop_pat.search(win):
            continue

        # Reject a window where non-target/other-crop terms appear unless own crop is actually paired with evidence
        if intent == "irrigation":
            if not _has_irrigation_evidence(win):
                continue
        elif intent_pat is not None:
            if not intent_pat.search(win):
                continue

        if specific_terms:
            win_lower = win.lower()
            if not any(_term_matches_text(t, win_lower) for t in specific_terms):
                continue

        return True

    return False


def validate_evidence(
    chunks: List[RetrievedChunk],
    query: str,
    crop: str,
    intent: str = "general",
    crop_stage: Optional[str] = None,
    min_chars: int = MIN_EVIDENCE_CHARS,
) -> EvidenceValidationResult:
    """
    Strictly validate retrieved chunks against target crop, query intent, and
    query-specific terminology (with domain synonyms).

    Per-chunk checks:
      - Non-empty and length >= min_chars
      - Not obvious TOC or non-actionable boilerplate (FOREWORD/INTRODUCTION/dotted leaders)
      - Metadata crop matches requested crop
      - Text is not other-crop/non-target-domain only; mixed-crop chunks must contain
        target crop + supporting evidence in the same local window
      - Text matches intent-specific evidence keywords (with herbicide spray-water guard
        for irrigation)
      - Text matches at least one specific query term (or equivalent synonym) when present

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
    specific_terms = _extract_specific_query_terms(query_terms, active_intent)

    valid_chunks: List[RetrievedChunk] = []
    rejected_chunks: List[Dict[str, Any]] = []
    own_crop_mention_present = False

    for chunk in chunks:
        text = (chunk.text or "").strip()
        evidence_text = _slice_from_target_crop_heading(text, target_crop)
        evidence_lower = evidence_text.lower()
        chunk_crop = normalize_crop_name(chunk.crop) or (chunk.crop or "").strip().lower()
        reasons: List[str] = []

        # 1. Substantive length
        if len(text) < min_chars:
            reasons.append(f"chunk_too_short ({len(text)} < {min_chars} chars)")

        # 2. Boilerplate / table-of-contents check
        bp_reason = _is_boilerplate_or_toc(text)
        if bp_reason:
            reasons.append(bp_reason)

        # 3. Metadata crop check
        if chunk_crop != target_crop:
            reasons.append(f"metadata_crop_mismatch (got '{chunk_crop}', expected '{target_crop}')")

        # 4. Text-level cross-crop / non-target contamination check
        mentions_own_crop = bool(own_crop_pat.search(text)) if own_crop_pat else False
        other_crops_found = [
            oc for oc, pat in CROP_TEXT_PATTERNS.items()
            if oc != target_crop and pat.search(text)
        ]
        non_target_found = bool(NON_TARGET_MARKERS_RE.search(text))

        if not mentions_own_crop and (other_crops_found or non_target_found):
            marker = ", ".join(other_crops_found) if other_crops_found else "non_target_crop_or_sector"
            reasons.append(f"unrelated_crop_or_domain_content ({marker})")

        # 5. Intent-specific evidence check (with spray-water guard for irrigation)
        intent_ok = True
        if active_intent == "irrigation":
            if not _has_irrigation_evidence(evidence_text):
                intent_ok = False
                if INTENT_EVIDENCE_PATTERNS["irrigation"].search(evidence_text):
                    reasons.append("incidental_spray_water_only (not irrigation evidence)")
                else:
                    reasons.append("intent_mismatch (no 'irrigation' evidence terms)")
        elif intent_pat is not None:
            if not intent_pat.search(evidence_text):
                intent_ok = False
                reasons.append(f"intent_mismatch (no '{active_intent}' evidence terms)")

        # 6. Query-specific term / synonym overlap check (applies even when intent != 'general')
        if specific_terms:
            if not any(_term_matches_text(term, evidence_lower) for term in specific_terms):
                reasons.append(
                    f"missing_query_specific_evidence (none of {specific_terms} or synonyms found)"
                )
        elif intent_pat is None and query_terms:
            if not any(_term_matches_text(term, evidence_lower) for term in query_terms):
                reasons.append("insufficient_query_term_overlap")

        # 7. Mixed-crop local-context check: if target crop co-occurs with other crop/domain markers,
        #    confirm the target crop itself is paired with supporting evidence locally.
        if (
            not reasons
            and mentions_own_crop
            and own_crop_pat is not None
            and intent_ok
            and (other_crops_found or non_target_found)
        ):
            if not _has_local_target_crop_context(
                text=text,
                target_crop=target_crop,
                own_crop_pat=own_crop_pat,
                intent=active_intent,
                intent_pat=intent_pat,
                specific_terms=specific_terms,
            ):
                marker = ", ".join(other_crops_found) if other_crops_found else "non_target_crop_or_sector"
                reasons.append(
                    f"mixed_crop_target_evidence_absent (target '{target_crop}' lacks local evidence alongside {marker})"
                )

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
                "specific_query_terms": specific_terms,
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
                "specific_query_terms": specific_terms,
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
            "specific_query_terms": specific_terms,
            "own_crop_mention_present": own_crop_mention_present,
        },
    )
