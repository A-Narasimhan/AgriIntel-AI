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
)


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


def has_conflicting_crop_heading(text: str, crop: str) -> bool:
    """Detect another crop named as the passage's leading section heading."""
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
    return False


def create_chunk_id(source: str, page: int, chunk_index: int, text_content: str) -> str:
    """Generate a deterministic, unique chunk ID with readable provenance prefix."""
    # Hash the text to ensure uniqueness even if chunk index collisions occur
    text_hash = hashlib.md5(text_content.encode("utf-8")).hexdigest()[:8]
    clean_source = source.replace(" ", "_").replace(".pdf", "")
    return f"{clean_source}_p{page}_c{chunk_index}_{text_hash}"


def validate_chunk_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure all required provenance fields are present and typed correctly for ChromaDB."""
    crop = normalize_crop_name(meta.get("crop", "general"))
    return {
        "crop": crop,
        "source": str(meta.get("source", "unknown")),
        "title": str(meta.get("title", "Agricultural Advisory Document")),
        "institution": str(meta.get("institution", "ICAR")),
        "page": int(meta.get("page", 1)),
        "year": int(meta.get("year", 2024)),
        "topic": str(meta.get("topic", "general_agriculture")),
        "chunk_index": int(meta.get("chunk_index", 0)),
    }
