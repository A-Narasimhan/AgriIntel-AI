"""
Query understanding and context extraction module.

Deterministically extracts crop, agricultural intent, and crop stage from farmer queries.
Does not introduce complex black-box classifiers or hallucinated entities.
"""

import re
from typing import Optional, Tuple
from app.rag.metadata import normalize_crop_name


CROP_KEYWORD_PATTERNS = {
    "rice": [r"\brice\b", r"\bpaddy\b", r"\bdhan\b", r"\boryza sativa\b"],
    "cotton": [r"\bcotton\b", r"\bkapas\b", r"\bpatti\b", r"\bgossypium\b"],
    "maize": [r"\bmaize\b", r"\bcorn\b", r"\bmakkai?\b", r"\bzea mays\b"],
    "groundnut": [
        r"\bgroundnut\b", r"\bpeanut\b", r"\bmungphali\b",
        r"\barachis hypogaea\b",
    ],
    "soybean": [r"\bsoybeans?\b", r"\bsoya\b", r"\bglycine max\b"],
}

UNSUPPORTED_CROP_KEYWORD_PATTERNS = {
    "barley": [r"\bbarley\b"],
    "chickpea": [r"\bchickpeas?\b", r"\bbengal\s+gram\b"],
    "chilli": [r"\bchill(?:i|ies)\b", r"\bchilis?\b"],
    "lentil": [r"\blentils?\b"],
    "mustard": [r"\bmustard\b"],
    "onion": [r"\bonions?\b"],
    "potato": [r"\bpotato(?:es)?\b"],
    "sorghum": [r"\bsorghum\b", r"\bjowar\b"],
    "sugarcane": [r"\bsugarcane\b"],
    "tomato": [r"\btomato(?:es)?\b"],
    "wheat": [r"\bwheat\b"],
}

INTENT_KEYWORD_PATTERNS = {
    "pest": [
        r"\bpests?\b", r"\binsects?\b", r"\bbollworms?\b", r"\barmyworms?\b",
        r"\bborers?\b", r"\bwhitefl(y|ies)\b", r"\baphids?\b", r"\bcaterpillars?\b",
        r"\bthrips?\b", r"\bjassids?\b", r"\bplanthoppers?\b", r"\binfestation\b"
        ,
        r"\bsemiloopers?\b", r"\bdefoliators?\b", r"\btobacco\s+caterpillars?\b",
        r"\bspodoptera\b", r"\bgram\s+pod\s+borers?\b"
    ],
    "disease": [
        r"\bdiseases?\b", r"\bfung(us|al)\b", r"\bblights?\b", r"\bblasts?\b",
        r"\brots?\b", r"\brusts?\b", r"\bspots?\b", r"\bmosaics?\b", r"\bwilts?\b",
        r"\bmildews?\b", r"\byellowing\b", r"\bleaf curl\b", r"\btikka\b",
        r"\bviruses?\b", r"\bymv\b", r"\bmymiv\b", r"\bmymv\b",
    ],
    "irrigation": [
        r"\birrigat(?:e|es|ed|ing|ion|ions)\b", r"\bwater(ing)?\b", r"\bdrought\b", r"\bmoisture\b",
        r"\bdrip\b", r"\bflooding\b"
    ],
    "nutrient_management": [
        r"\bfertiliz(er|ers)\b", r"\bnutrients?\b", r"\burea\b", r"\bnpk\b",
        r"\bdap\b", r"\bpotash\b", r"\bzinc\b", r"\bcompost\b", r"\bdeficiency\b"
    ],
    "weed": [
        r"\bweeds?\b", r"\bweeding\b", r"\bherbicides?\b", r"\bweedicides?\b"
    ],
    "cultivation": [
        r"\bsow(ing)?\b", r"\bseed rate\b", r"\bvariet(y|ies)\b", r"\bspacing\b",
        r"\btransplanting\b", r"\bnursery\b", r"\bland prep(aration)?\b"
    ],
    "harvesting": [
        r"\bharvest(?:ed|ing)?\b", r"\bpick(?:ed|ing)?\b",
        r"\bthresh(?:ed|ing)?\b", r"\byield\b", r"\bmaturity\b",
        r"\bstorage\b", r"\bripen(?:ing|ed)?\b"
    ],
    "weather": [
        r"\brain(fall)?\b", r"\btemperature\b", r"\bfrost\b", r"\bweather\b", r"\bheat wave\b"
    ],
}

STAGE_KEYWORD_PATTERNS = {
    "seedling / nursery": [r"\bseedling\b", r"\bnursery\b", r"\bgermination\b"],
    "vegetative": [r"\bvegetative\b", r"\btillering\b", r"\bbranching\b"],
    "flowering / reproductive": [r"\bflowering\b", r"\bpanicle\b", r"\bsilking\b", r"\bsquaring\b"],
    "boll / pod / grain formation": [r"\bboll formation\b", r"\bpod\b", r"\bgrain filling\b", r"\bpegging\b"],
    "maturity / harvesting": [r"\bmaturity\b", r"\bharvest(ing)?\b", r"\bripening\b"],
}


class QueryUnderstandingService:
    """Extracts agricultural intent, target crop, and growth stage deterministically."""

    @staticmethod
    def extract_query_crop(query: str) -> Optional[str]:
        """Return the crop explicitly named in the query, if any."""
        q_lower = query.lower()
        for crop, patterns in CROP_KEYWORD_PATTERNS.items():
            if any(re.search(pattern, q_lower) for pattern in patterns):
                return crop
        return None

    @staticmethod
    def extract_unsupported_crop(query: str) -> Optional[str]:
        """Return a recognized crop that is outside the configured crop scope."""
        q_lower = query.lower()
        for crop, patterns in UNSUPPORTED_CROP_KEYWORD_PATTERNS.items():
            if any(re.search(pattern, q_lower) for pattern in patterns):
                return crop
        return None

    def extract_context(
        self,
        query: str,
        explicit_crop: Optional[str] = None,
        explicit_stage: Optional[str] = None,
    ) -> Tuple[Optional[str], str, Optional[str]]:
        """
        Returns (detected_crop, intent, detected_stage).
        """
        # 1. Crop resolution
        crop = normalize_crop_name(explicit_crop)
        if not crop:
            crop = self.extract_query_crop(query)

        # 2. Intent resolution. Keep the historical primary intent in this tuple.
        intents = self.extract_intents(query)
        intent = intents[0] if intents else "general"

        # 3. Growth stage resolution
        q_lower = query.lower()
        stage = explicit_stage
        if not stage:
            for s_name, patterns in STAGE_KEYWORD_PATTERNS.items():
                if any(re.search(pat, q_lower) for pat in patterns):
                    stage = s_name
                    break

        return crop, intent, stage

    @staticmethod
    def extract_intents(query: str) -> list[str]:
        """Return every explicitly detected intent in stable priority order."""
        q_lower = query.lower()
        return [
            intent
            for intent, patterns in INTENT_KEYWORD_PATTERNS.items()
            if any(re.search(pattern, q_lower) for pattern in patterns)
        ] or ["general"]

    @staticmethod
    def extract_disease_terms(query: str) -> list[str]:
        """Return specific disease aliases without collapsing YMV into generic mosaic."""
        query_lower = re.sub(r"\s+", " ", query.lower().replace("-", " "))
        if re.search(
            r"\b(?:yellow mosaic|ymv|ymd|mymiv|mymv)\b",
            query_lower,
        ):
            return [
                "yellow mosaic",
                "yellow mosaic virus",
                "yellow mosaic disease",
                "ymv",
                "ymd",
                "mymiv",
                "mymv",
            ]
        if re.search(
            r"\b(?:tikka|early leaf spots?|late leaf spots?)\b",
            query_lower,
        ) and re.search(r"\b(?:groundnut|peanut|arachis hypogaea)\b", query_lower):
            return ["tikka", "early leaf spot", "late leaf spot", "leaf spot"]

        disease_terms = (
            "blast", "tikka", "blight", "rust", "wilt", "mildew", "rot",
            "smut", "anthracnose", "cercospora", "damping off", "leaf spot",
            "brown spot", "leaf curl", "mosaic",
        )
        matched = [
            term
            for term in disease_terms
            if re.search(rf"\b{re.escape(term)}\b", query_lower)
        ]
        if "tikka" in matched:
            return [term for term in matched if term != "leaf spot"]
        return matched

    @staticmethod
    def disease_evidence_bounds(
        text: str,
        query: str,
    ) -> Optional[Tuple[int, int]]:
        """Locate the soybean yellow-mosaic passage, excluding adjacent diseases."""
        query_lower = query.lower()
        if not re.search(
            r"\b(?:yellow mosaic|ymv|ymd|mymiv|mymv)\b",
            query_lower,
        ):
            return None

        target = re.search(
            r"\b(?:ymd\s+caused\s+by|yellow\s+mosaic|mymiv|mymv|ymv)\b",
            text,
            re.IGNORECASE,
        )
        if not target:
            return None

        next_heading = re.search(
            r"\b\d{1,2}\.\s+[A-Z][a-z]+",
            text[target.end():],
        )
        end = (
            target.end() + next_heading.start()
            if next_heading
            else len(text)
        )
        return target.start(), end

    @staticmethod
    def extract_topics(query: str) -> list[str]:
        """Extract normalized named agricultural topics for lexical and semantic ranking."""
        normalized = re.sub(r"\s+", " ", query.lower().replace("-", " ")).strip()
        topics = []
        aliases = (
            ("fall armyworm", ("fall armyworm", "fall army worm", " spodoptera ")),
            ("rice blast", ("rice blast", "paddy blast", "blast disease")),
            ("stem borer", ("stem borer", "stem borers")),
            ("brown plant hopper", ("brown plant hopper", "brown planthopper")),
            ("fertilizer", ("fertilizer", "fertiliser", "urea", "npk", "dap", "potash")),
        )
        for topic, terms in aliases:
            if any(term.strip() in normalized for term in terms):
                topics.append(topic)
        return topics


query_service = QueryUnderstandingService()
