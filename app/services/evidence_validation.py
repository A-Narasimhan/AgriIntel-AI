"""Shared checks for distinguishing advisory evidence from document structure."""

import re
from typing import Optional


_ACTION_VERBS = re.compile(
    r"\b(?:apply|avoid|control|destroy|give|hand[- ]pick|inspect|irrigate|"
    r"maintain|manage|monitor|provide|recommend(?:ed|ation)?|remove|"
    r"schedule|scout|spray|treat|use)\b",
    re.IGNORECASE,
)
_SHORT_PREDICATE = re.compile(
    r"\b(?:is|are|was|were|appear|appears|cause|causes|include|includes|use|uses|has|have|"
    r"require|requires|prevent|prevents|reduce|reduces|increase|increases|"
    r"show|shows|should|must|recommended|necessary|important|critical|crucial)\b",
    re.IGNORECASE,
)
_TABLE_HEADER = re.compile(
    r"\b(?:technology\s+)?category\s+lead\s+developer\s+centre\b|"
    r"\b(?:s\.?\s*no\.?|serial\s+no\.?)\s+"
    r"(?:technology|recommendation|practice|name)\b",
    re.IGNORECASE,
)
_TABLE_ROW = re.compile(
    r"\b(?:NGP|SIR)\s+\d{1,2}\s+.{0,180}\b"
    r"(?:Technology|Model|Product|Method)\s+Dr\.?",
    re.IGNORECASE,
)
_MALFORMED_DATE = re.compile(
    r"\b\d+[^\x00-\x7F]{1,3}\s+"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
    r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|"
    r"Nov(?:ember)?|Dec(?:ember)?)\b",
    re.IGNORECASE,
)
_VARIETY_CROP_LABELS = (
    "rice", "paddy", "cotton", "maize", "groundnut", "peanut", "soybean",
    "soya", "niger", "sesame", "sunflower", "pigeonpea", "pigeon pea",
    "arhar", "redgram", "red gram", "chickpea", "green gram", "black gram",
    "cowpea",
)
_STAGE_GROUPS = (
    ("flowering", "flower initiation"),
    ("pegging", "peg penetration", "peg formation"),
    (
        "boll formation", "boll development", "boll filling", "fruiting", "squaring",
    ),
    ("pod formation", "pod development", "pod filling"),
    ("grain filling", "tasseling", "silking", "booting", "panicle"),
    (
        "tillering", "seedling", "vegetative", "knee stage", "knee-high",
        "knee high",
    ),
    ("maturity", "ripening", "harvesting"),
)


def is_non_advisory_structure(text: str) -> bool:
    """Reject contents lists, headings, and short incomplete fragments."""
    normalized = " ".join((text or "").split())
    if not normalized:
        return True

    if re.search(r"\bfor\s+of\b", normalized, re.IGNORECASE):
        return True

    if re.match(
        r"^(?:table of contents|contents(?:\s+page)?|index of|chapter contents)\b",
        normalized,
        re.IGNORECASE,
    ):
        return True
    if _TABLE_HEADER.search(normalized) or _TABLE_ROW.search(normalized):
        return True
    category_count = sum(
        len(re.findall(rf"\b{category}\b", normalized, re.IGNORECASE))
        for category in ("Technology", "Model", "Product", "Method")
    )
    if (
        category_count >= 2
        and len(re.findall(r"\bDr\.?", normalized, re.IGNORECASE)) >= 2
        and len(re.findall(r"\b(?:19|20)\d{2}\b", normalized)) >= 2
    ):
        return True
    if _MALFORMED_DATE.search(normalized):
        return True
    if re.search(r"\bvariet(?:y|ies)\b", normalized, re.IGNORECASE) and sum(
        bool(re.search(rf"\b{re.escape(crop)}\s*:", normalized, re.IGNORECASE))
        for crop in _VARIETY_CROP_LABELS
    ) >= 3:
        return True

    formulation_labels = {
        "EC", "SL", "SC", "WP", "WG", "WDG", "GR", "SP", "DF",
        "EW", "CS", "OD", "FS", "ZC", "SE", "ME",
    }
    numbered_items = [
        label
        for label in re.findall(
            r"(?:^|\s)\d{1,2}(?:[.)])?\s+([A-Z][A-Za-z]*)",
            normalized,
        )
        if label.upper() not in formulation_labels
    ]
    punctuation_count = len(re.findall(r"[.!?](?:\s|$)", normalized))
    sentence_endings = max(
        0,
        punctuation_count
        - len(re.findall(r"(?:^|\s)\d{1,2}\.\s+", normalized)),
    )
    if len(numbered_items) >= 2 and sentence_endings < 2:
        return True

    if len(normalized.split()) <= 12:
        starts_with_action = bool(_ACTION_VERBS.match(normalized))
        has_action_clause = bool(re.search(
            r"[:,;]\s*(?:apply|avoid|control|give|irrigate|maintain|manage|"
            r"monitor|provide|recommend|remove|schedule|spray|treat|use)\b",
            normalized,
            re.IGNORECASE,
        ))
        if (
            not starts_with_action
            and not has_action_clause
            and not _SHORT_PREDICATE.search(normalized)
        ):
            return True

    return False


def has_irrigation_action(text: str) -> bool:
    """Require an agronomic action, schedule, or explicit timing recommendation."""
    content = " ".join((text or "").lower().split())
    patterns = (
        r"\balternate wetting and drying\b.{0,80}\bfrom\s+\d+\s*das\b",
        r"\b(?:irrigation|watering|water management|water application)\b"
        r".{0,120}\b(?:should|must|recommended|necessary|required|important|"
        r"critical|crucial|essential|given|provided|scheduled|applied|managed)\b",
        r"\b(?:provide|give|schedule|irrigate|maintain|manage|ensure|increase|"
        r"reduce|avoid|prevent|drain)\b.{0,80}\b(?:supplemental |protective )?"
        r"(?:irrigation|soil moisture|water levels?|water supply|water stress|"
        r"moisture stress|waterlogging|water stagnation|standing water|drainage)\b",
        r"\bapply\b.{0,40}\b(?:irrigation|water to (?:the )?field|"
        r"water to soil)\b",
        r"\b(?:irrigations?|watering)\s+(?:every|once|weekly|fortnightly|"
        r"should|must|is|are)\b",
    )
    return any(re.search(pattern, content) for pattern in patterns)


def has_harvest_evidence(text: str, query: str = "") -> bool:
    """Require a harvest action connected to a documented timing or maturity cue."""
    content = " ".join((text or "").lower().split())
    query_text = (query or "").lower()
    requested_harvest_parts = re.findall(
        r"\b(panicles?|grains?|bolls?|pods?|cobs?|ears?)\b",
        query_text,
    )
    if requested_harvest_parts and not any(
        re.search(rf"\b{re.escape(part.rstrip('s'))}s?\b", content)
        for part in requested_harvest_parts
    ):
        return False
    if "fodder" in content or "forage" in content:
        if not re.search(r"\b(fodder|forage)\b", query_text):
            return False
    actions = list(re.finditer(
        r"\b(?:harvest(?:ed|ing)?|pick(?:ed|ing)?|thresh(?:ed|ing)?)\b",
        content,
    ))
    signals = list(re.finditer(
        r"\b(?:matur(?:e|es|ed|ity)|ripe|ripen(?:s|ed|ing)?|"
        r"physiological maturity|golden yellow|straw[- ]colou?red|"
        r"milk[- ]ripe|dough stage|open\s+bolls?|pod\s+colour\s+change|"
        r"husk\s+turns?\s+brown|grains?\s+(?:become|turn)\s+hard\s+and\s+glossy)\b",
        content,
    ))
    signals.extend(re.finditer(
        r"\b\d+(?:-\d+)?\s*(?:days?|das)\s+after\s+sowing\b",
        content,
    ))
    return any(
        abs(action.start() - signal.start()) <= 100
        for action in actions
        for signal in signals
    )


def irrigation_stage_matches(
    text: str,
    query: str,
    crop_stage: Optional[str] = None,
) -> bool:
    """Check stage-specific water guidance against query and explicit stage."""
    stage_groups = _STAGE_GROUPS
    content = " ".join((text or "").lower().split())
    query_text = query.lower()
    matching_explicit_groups = []
    requested_groups = [
        group for group in stage_groups
        if any(term in query_text for term in group)
    ]
    explicit_stage = (crop_stage or "").lower()
    if explicit_stage:
        matching_explicit_groups = [
            group for group in stage_groups
            if any(term in explicit_stage for term in group)
        ]
        requested_groups.extend(
            group for group in matching_explicit_groups
            if group not in requested_groups
        )

    if requested_groups and not all(
        any(term in content for term in group)
        for group in requested_groups
    ):
        return False

    evidence_stage_groups = [
        group for group in stage_groups
        if any(term in content for term in group)
    ]
    if matching_explicit_groups:
        if evidence_stage_groups and not any(
            group in evidence_stage_groups
            for group in matching_explicit_groups
        ):
            return False
    return True


def has_requested_irrigation_evidence(
    text: str,
    query: str,
    crop_stage: Optional[str] = None,
) -> bool:
    """Require the requested irrigation method as well as actionable evidence."""
    content = " ".join((text or "").split())
    if re.search(
        r"\b(?:alternate wetting and drying|awd)\b",
        query,
        re.IGNORECASE,
    ) and not re.search(
        r"\balternate wetting and drying\b",
        content,
        re.IGNORECASE,
    ):
        return False
    return (
        has_irrigation_action(content)
        and irrigation_stage_matches(content, query, crop_stage)
    )


def agronomic_stage_matches(
    text: str,
    query: str,
    crop_stage: Optional[str] = None,
) -> bool:
    """Reject explicit stage-bound advice when it conflicts with the supplied stage."""
    if not crop_stage:
        return True

    stage = crop_stage.lower()
    if "harvesting" in stage and has_harvest_evidence(text, query):
        return True
    if re.search(
        r"\b(?:early|initial)\s+(?:growth\s+)?stages?\b",
        text,
        re.IGNORECASE,
    ) and not any(
        term in stage
        for term in ("early", "seedling", "nursery", "germination", "vegetative")
    ):
        return False
    content = text.lower()
    if not any(
        term in content
        for group in _STAGE_GROUPS
        for term in group
    ):
        return True
    return irrigation_stage_matches(text, query, crop_stage)
