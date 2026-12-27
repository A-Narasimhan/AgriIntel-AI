"""
Text chunking module with page boundary and provenance preservation.

Chunking requirements:
- Target size: ~1000 characters
- Target overlap: ~100 characters
- Strict page preservation: chunks do not cross page boundaries so provenance stays accurate.
- Retains paragraph structure and filters meaningless fragments.
"""

import re
from typing import List, Dict, Any, Optional, Tuple

CROP_ALIASES: Dict[str, List[str]] = {
    "rice": ["rice", "paddy", "oryza"],
    "cotton": ["cotton", "kapas", "gossypium"],
    "maize": ["maize", "corn", "zea mays"],
    "groundnut": ["groundnut", "peanut", "arachis"],
    "soybean": ["soybean", "soya", "glycine max"],
}


def is_chunk_relevant_to_crop(text: str, target_crop: Optional[str]) -> bool:
    """
    Determine if chunk text is relevant to the target crop.
    Rejects chunks that discuss other crops or conflicting crop-specific stages
    while having no mention of the target crop, preventing cross-crop
    contamination from multi-crop publications.
    """
    if not target_crop or not text:
        return True

    from app.rag.metadata import (
        has_conflicting_crop_context,
        has_conflicting_crop_heading,
        has_other_crop_mention,
        normalize_crop_name,
    )
    norm_crop = normalize_crop_name(target_crop)
    if not norm_crop or norm_crop not in CROP_ALIASES:
        return True

    text_lower = text.lower()
    target_kws = CROP_ALIASES.get(norm_crop, [norm_crop])
    has_target = any(re.search(rf"\b{re.escape(kw)}\b", text_lower) for kw in target_kws)

    if has_conflicting_crop_heading(text, norm_crop):
        return False

    # If the chunk explicitly discusses another crop (supported or non-supported)
    # or crop-specific stage/structure and lacks any mention of the target crop,
    # it is contaminated cross-crop content.
    if not has_target and (
        has_other_crop_mention(text_lower, norm_crop)
        or has_conflicting_crop_context(text_lower, norm_crop)
    ):
        return False

    return True


def split_page_by_crop_sections(text: str) -> List[Tuple[Optional[str], str]]:
    """Split a page into (section_crop, section_text) pairs at standalone headings."""
    from app.rag.metadata import standalone_crop_heading_from_line

    sections: List[Tuple[Optional[str], str]] = []
    current_section: Optional[str] = None
    buffer: List[str] = []

    for line in text.splitlines():
        heading = standalone_crop_heading_from_line(line)
        if heading:
            if buffer:
                section_text = "\n".join(buffer).strip()
                if section_text:
                    sections.append((current_section, section_text))
                buffer = []
            current_section = heading
            buffer.append(line)
        else:
            buffer.append(line)

    if buffer:
        section_text = "\n".join(buffer).strip()
        if section_text:
            sections.append((current_section, section_text))

    return sections or [(None, text)]


def clean_text(text: str) -> str:
    """Clean extracted PDF text while preserving sentence structure."""
    if not text:
        return ""
    # Replace carriage returns and excessive whitespace
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse 3+ consecutive newlines into double newline (paragraphs)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse multiple inline spaces
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def normalize_pdf_text(text: str) -> str:
    """Expand PDF glyph variants for common ligatures and beta symbol encoding."""
    replacements = {
        "\u03d0": "f",
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
    }
    return text.translate(str.maketrans(replacements))


def repair_chunk_start(text: str) -> str:
    """Drop a legacy overlap fragment when a stored chunk starts mid-sentence."""
    cleaned = text.strip()
    if not cleaned or not cleaned[0].islower():
        return cleaned
    boundary = re.search(r"[.!?]\s+", cleaned)
    return cleaned[boundary.end():].lstrip() if boundary else cleaned


def _overlap_from_sentence_boundary(text: str, overlap: int) -> str:
    """Keep overlap context without starting the next chunk mid-sentence."""
    tail = text[-overlap:] if len(text) > overlap else text
    boundary = max(tail.rfind("."), tail.rfind("!"), tail.rfind("?"))
    return tail[boundary + 1:].strip() if boundary >= 0 else ""


def _annotate_and_filter_chunks(
    chunks: List[Dict[str, Any]],
    base_metadata: Dict[str, Any],
    section_crop: Optional[str],
    filter_crop: bool,
) -> List[Dict[str, Any]]:
    from app.rag.metadata import resolve_section_crop_attribution

    target_crop = base_metadata.get("crop")
    result: List[Dict[str, Any]] = []
    for chunk in chunks:
        if target_crop:
            attribution = resolve_section_crop_attribution(
                chunk["text"],
                target_crop,
                section_crop=section_crop,
            )
            if attribution["section_crop"]:
                chunk["metadata"]["section_crop"] = attribution["section_crop"]
            chunk["metadata"]["crop_attribution_status"] = attribution[
                "crop_attribution_status"
            ]
            if filter_crop and (
                attribution["crop_attribution_status"] == "other_crop"
                or not is_chunk_relevant_to_crop(chunk["text"], target_crop)
            ):
                continue
        result.append(chunk)
    return result


def _chunk_single_section(
    cleaned: str,
    page_number: int,
    base_metadata: Dict[str, Any],
    chunk_size: int,
    chunk_overlap: int,
    min_chunk_length: int,
) -> List[Dict[str, Any]]:
    if len(cleaned) < min_chunk_length:
        return []

    if len(cleaned) <= chunk_size:
        return [{
            "text": cleaned,
            "metadata": {
                **base_metadata,
                "page": page_number,
                "chunk_index": 0,
            },
        }]

    paragraphs = cleaned.split("\n\n")
    chunks: List[Dict[str, Any]] = []
    current_chunk = ""
    chunk_idx = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if len(current_chunk) + len(para) + 2 <= chunk_size:
            current_chunk = f"{current_chunk}\n\n{para}".strip()
        else:
            if current_chunk:
                chunks.append({
                    "text": current_chunk,
                    "metadata": {
                        **base_metadata,
                        "page": page_number,
                        "chunk_index": chunk_idx,
                    },
                })
                chunk_idx += 1
                overlap_text = _overlap_from_sentence_boundary(current_chunk, chunk_overlap)
                current_chunk = f"{overlap_text}\n\n{para}".strip()
            else:
                sentences = re.split(r"(?<=[.!?])\s+", para)
                sub_chunk = ""
                for sent in sentences:
                    if len(sub_chunk) + len(sent) + 1 <= chunk_size:
                        sub_chunk = f"{sub_chunk} {sent}".strip()
                    else:
                        if sub_chunk:
                            chunks.append({
                                "text": sub_chunk,
                                "metadata": {
                                    **base_metadata,
                                    "page": page_number,
                                    "chunk_index": chunk_idx,
                                },
                            })
                            chunk_idx += 1
                            overlap_text = _overlap_from_sentence_boundary(sub_chunk, chunk_overlap)
                            sub_chunk = f"{overlap_text} {sent}".strip()
                        else:
                            chunks.append({
                                "text": sent,
                                "metadata": {
                                    **base_metadata,
                                    "page": page_number,
                                    "chunk_index": chunk_idx,
                                },
                            })
                            chunk_idx += 1
                            sub_chunk = ""
                current_chunk = sub_chunk

    if current_chunk and len(current_chunk) >= min_chunk_length:
        chunks.append({
            "text": current_chunk,
            "metadata": {
                **base_metadata,
                "page": page_number,
                "chunk_index": chunk_idx,
            },
        })
    return chunks


def chunk_page_text(
    text: str,
    page_number: int,
    base_metadata: Dict[str, Any],
    chunk_size: int = 300,
    chunk_overlap: int = 50,
    min_chunk_length: int = 40,
    filter_crop: bool = True,
) -> List[Dict[str, Any]]:
    """
    Split text from a single page into overlapping chunks.
    Preserves page boundaries so every chunk can be cited to its exact page.
    Tracks standalone crop/category headings per section and optionally
    applies crop-specific filtering to eliminate cross-crop contamination.
    """
    cleaned = clean_text(text)
    if len(cleaned) < min_chunk_length:
        return []

    sections = split_page_by_crop_sections(cleaned)
    all_chunks: List[Dict[str, Any]] = []
    for section_crop, section_text in sections:
        section_chunks = _chunk_single_section(
            cleaned=section_text,
            page_number=page_number,
            base_metadata=base_metadata,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            min_chunk_length=min_chunk_length,
        )
        all_chunks.extend(
            _annotate_and_filter_chunks(
                section_chunks,
                base_metadata=base_metadata,
                section_crop=section_crop,
                filter_crop=filter_crop,
            )
        )

    for idx, chunk in enumerate(all_chunks):
        chunk["metadata"]["chunk_index"] = idx

    return all_chunks
