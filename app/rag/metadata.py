"""
Metadata validation and provenance utilities for agricultural chunks.
"""

from typing import Dict, Any, Optional
import hashlib
import re


_CROP_MENTION_TERMS = {
    "rice": ("rice", "paddy", "dhan"),
    "cotton": ("cotton", "kapas"),
    "maize": ("maize", "corn", "makkai"),
    "groundnut": ("groundnut", "peanut", "mungphali"),
    "soybean": ("soybean", "soya"),
}
_OTHER_CROP_TERMS = (
    "banana", "cocoa", "nutmeg", "black pepper", "ginger", "sesame",
    "grape", "mango", "niger", "sunflower", "castor", "coconut",
    "arecanut", "coffee", "sugarcane", "okra", "tomato",
    "ridge gourd", "cucurbit", "cucurbits", "cucurbitaceous",
    "brinjal", "eggplant", "chilli", "capsicum", "turmeric",
    "litchi", "papaya", "onion", "guar", "finger millet", "ragi",
    "pigeonpea", "pigeon pea", "arhar", "redgram", "red gram",
    "chickpea", "green gram", "black gram", "cowpea", "mung bean",
    "lentil", "jowar", "sorghum", "wheat", "barley", "moong",
    "summer moong", "rajmash", "kidney bean", "kidney beans",
)
_CROP_SECTION_CATEGORIES = {
    "oilseed crops": {"groundnut", "soybean"},
    "pulse crops": {"groundnut", "soybean"},
    "cereal crops": {"rice", "maize"},
    "cereal-grain crops": {"rice", "maize"},
    "fibre crops": {"cotton"},
    "fiber crops": {"cotton"},
    "fruit crops": set(),
    "vegetable crops": set(),
    "other crops": set(),
}
_CROP_SPECIFIC_CONTEXT_PATTERNS = {
    "rice": (
        r"\bpaddy\b",
        r"\bpanicle(?:\s+initiation)?\b",
        r"\bpuddling\b",
    ),
    "cotton": (
        r"\bboll(?:\s+(?:formation|development|filling))?\b",
        r"\bsquaring\b",
        r"\bkapas\b",
    ),
    "maize": (
        r"\bwhorl(?:\s+formation)?\b",
        r"\btassel(?:ing|ling)?\b",
        r"\bsilking\b",
        r"\bcob\b",
    ),
    "groundnut": (
        r"\bpeg\s+penetration\b",
        r"\bpegging\b",
    ),
    "soybean": (
        r"\byellow\s+mosaic(?:\s+(?:virus|disease))?\b",
        r"\b(?:ymv|ymd|mymiv|mymv)\b",
    ),
}


def normalize_crop_name(crop: Optional[str]) -> Optional[str]:
    """Normalize crop name to canonical lowercase form."""
    if not crop:
        return None
    crop_clean = crop.strip().lower()
    crop_map = {
        "rice": "rice",
        "paddy": "rice",
        "cotton": "cotton",
        "kapas": "cotton",
        "maize": "maize",
        "corn": "maize",
        "groundnut": "groundnut",
        "peanut": "groundnut",
        "soybean": "soybean",
        "soya": "soybean",
        "soya bean": "soybean",
    }
    return crop_map.get(crop_clean, crop_clean)


def has_other_crop_mention(text: str, crop: str) -> bool:
    """Return whether text explicitly names a crop other than the target."""
    normalized_crop = normalize_crop_name(crop)
    if not normalized_crop or not text:
        return False
    terms = [
        term
        for other_crop, aliases in _CROP_MENTION_TERMS.items()
        if other_crop != normalized_crop
        for term in aliases
    ]
    terms.extend(_OTHER_CROP_TERMS)
    normalized_text = text.lower()
    return any(
        re.search(rf"\b{re.escape(term)}\b", normalized_text)
        for term in terms
    )


def crop_heading_from_text(text: str) -> Optional[str]:
    """Return a crop or crop-category heading that sets the passage context."""
    lines = text.splitlines()
    for line in lines:
        normalized_line = line.strip().lower().strip(":")
        for heading in _CROP_SECTION_CATEGORIES:
            if re.search(
                rf"(?:^{re.escape(heading)}\b|\b{re.escape(heading)}$)",
                normalized_line,
            ):
                return heading
    heading_to_crop = {
        term: crop_name
        for crop_name, aliases in _CROP_MENTION_TERMS.items()
        for term in aliases
    }
    heading_to_crop.update({term: term for term in _OTHER_CROP_TERMS})
    for line in (line.strip().lower().strip(":") for line in lines):
        for term, crop_name in heading_to_crop.items():
            if re.match(rf"^{re.escape(term)}\b", line):
                return normalize_crop_name(crop_name)
    return None


def crop_heading_matches(heading: str, crop: str) -> bool:
    """Return whether a crop or crop-category heading includes the target crop."""
    normalized_crop = normalize_crop_name(crop)
    if heading in _CROP_SECTION_CATEGORIES:
        return normalized_crop in _CROP_SECTION_CATEGORIES[heading]
    return normalize_crop_name(heading) == normalized_crop


def has_conflicting_crop_context(text: str, crop: str) -> bool:
    """Detect crop-specific stages or structures that contradict the target crop."""
    normalized_crop = normalize_crop_name(crop)
    if not normalized_crop or not text:
        return False
    return any(
        other_crop != normalized_crop
        and any(
            re.search(pattern, text, re.IGNORECASE)
            for pattern in patterns
        )
        for other_crop, patterns in _CROP_SPECIFIC_CONTEXT_PATTERNS.items()
    )


def has_conflicting_crop_heading(
    text: str,
    crop: str,
    position: Optional[int] = None,
) -> bool:
    """Detect a crop name or crop-group heading that contradicts the passage."""
    normalized_crop = normalize_crop_name(crop)
    if not normalized_crop or not text:
        return False
    heading_to_crop = {
        term: crop_name
        for crop_name, aliases in _CROP_MENTION_TERMS.items()
        for term in aliases
    }
    heading_to_crop.update({term: term for term in _OTHER_CROP_TERMS})
    for line in (line.strip().lower().strip(":") for line in text.splitlines()):
        if not line:
            continue
        heading_crop = heading_to_crop.get(line)
        if heading_crop:
            return heading_crop != normalized_crop
    category_members = {
        r"\b(?:oilseed|pulse)\s+crops?\b": {"groundnut", "soybean"},
        r"\b(?:cereal|cereal-grain)\s+crops?\b": {"rice", "maize"},
        r"\b(?:fibre|fiber)\s+crops?\b": {"cotton"},
    }
    target_terms = _CROP_MENTION_TERMS.get(normalized_crop, (normalized_crop,))
    target_positions = [
        match.start()
        for term in target_terms
        for match in re.finditer(rf"\b{re.escape(term)}\b", text, re.IGNORECASE)
    ]
    for pattern, allowed_crops in category_members.items():
        if normalized_crop in allowed_crops:
            continue
        headings = list(re.finditer(pattern, text, re.IGNORECASE))
        if not headings:
            continue
        if position is None:
            first_target = min(target_positions, default=len(text) + 1)
            if headings[0].start() < first_target:
                return True
            continue
        prior_headings = [
            heading for heading in headings if heading.start() < position
        ]
        if not prior_headings:
            continue
        latest_heading = prior_headings[-1]
        section_text = text[latest_heading.end():position]
        if not any(
            re.search(rf"\b{re.escape(term)}\b", section_text, re.IGNORECASE)
            for term in target_terms
        ):
            return True
    return False


def create_chunk_id(source: str, page: int, chunk_index: int, text_content: str) -> str:
    """Generate a deterministic, unique chunk ID with readable provenance prefix."""
    # Hash the text to ensure uniqueness even if chunk index collisions occur
    text_hash = hashlib.md5(text_content.encode("utf-8")).hexdigest()[:8]
    clean_source = source.replace(" ", "_").replace(".pdf", "")
    return f"{clean_source}_p{page}_c{chunk_index}_{text_hash}"


def standalone_crop_heading_from_line(line: str) -> Optional[str]:
    """Return a canonical crop or crop-category name if a line is a standalone heading."""
    cleaned = line.strip().lower().strip(":")
    if not cleaned:
        return None
    if cleaned in _CROP_SECTION_CATEGORIES:
        return cleaned
    heading_to_crop = {
        term: crop_name
        for crop_name, aliases in _CROP_MENTION_TERMS.items()
        for term in aliases
    }
    heading_to_crop.update({term: term for term in _OTHER_CROP_TERMS})
    matched = heading_to_crop.get(cleaned)
    return normalize_crop_name(matched) if matched else None


def resolve_section_crop_attribution(
    text: str,
    document_crop: Optional[str],
    section_crop: Optional[str] = None,
) -> Dict[str, Optional[str]]:
    """Classify a chunk's crop attribution using section heading and text context.

    Returns ``crop``, ``section_crop``, and ``crop_attribution_status`` in
    ``{"verified", "ambiguous", "other_crop"}``.
    """
    norm_doc_crop = normalize_crop_name(document_crop)
    active_section = section_crop or crop_heading_from_text(text)
    if not text or not norm_doc_crop:
        return {
            "crop": norm_doc_crop or "general",
            "section_crop": active_section,
            "crop_attribution_status": "ambiguous",
        }

    text_lower = text.lower()
    target_terms = _CROP_MENTION_TERMS.get(norm_doc_crop, (norm_doc_crop,))
    has_target = any(
        re.search(rf"\b{re.escape(term)}\b", text_lower)
        for term in target_terms
    )
    has_other = has_other_crop_mention(text_lower, norm_doc_crop)
    has_conflict_context = has_conflicting_crop_context(text_lower, norm_doc_crop)

    if active_section and not crop_heading_matches(active_section, norm_doc_crop):
        if has_target and not has_other and not has_conflict_context:
            return {
                "crop": norm_doc_crop,
                "section_crop": norm_doc_crop,
                "crop_attribution_status": "verified",
            }
        return {
            "crop": (
                active_section
                if active_section in _CROP_MENTION_TERMS
                else "other_crop"
            ),
            "section_crop": active_section,
            "crop_attribution_status": "other_crop",
        }

    if (has_other or has_conflict_context) and not has_target:
        return {
            "crop": "other_crop",
            "section_crop": active_section,
            "crop_attribution_status": "other_crop",
        }

    if active_section and crop_heading_matches(active_section, norm_doc_crop):
        if has_conflict_context and not has_target:
            return {
                "crop": "ambiguous",
                "section_crop": active_section,
                "crop_attribution_status": "ambiguous",
            }
        return {
            "crop": norm_doc_crop,
            "section_crop": active_section,
            "crop_attribution_status": "verified",
        }

    if has_target:
        return {
            "crop": norm_doc_crop,
            "section_crop": active_section or norm_doc_crop,
            "crop_attribution_status": "verified",
        }

    return {
        "crop": norm_doc_crop,
        "section_crop": active_section,
        "crop_attribution_status": "ambiguous",
    }


def validate_chunk_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure all required provenance fields are present and typed correctly for ChromaDB."""
    crop = normalize_crop_name(meta.get("crop", "general"))
    validated: Dict[str, Any] = {
        "crop": crop,
        "source": str(meta.get("source", "unknown")),
        "title": str(meta.get("title", "Agricultural Advisory Document")),
        "institution": str(meta.get("institution", "ICAR")),
        "page": int(meta.get("page", 1)),
        "year": int(meta.get("year", 2024)),
        "topic": str(meta.get("topic", "general_agriculture")),
        "chunk_index": int(meta.get("chunk_index", 0)),
    }
    if meta.get("section_crop"):
        validated["section_crop"] = str(meta["section_crop"])
    if meta.get("crop_attribution_status"):
        validated["crop_attribution_status"] = str(meta["crop_attribution_status"])
    return validated
