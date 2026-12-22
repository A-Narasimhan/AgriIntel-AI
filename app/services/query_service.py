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
    "cotton": [
        r"\bcotton\b", r"\bcotten\b", r"\bkapas\b", r"\bpatti\b",
        r"\bgossypium\b",
    ],
    "maize": [
        r"\bmaize\b", r"\bmaiz\b", r"\bcorn\b", r"\bmakkai?\b",
        r"\bzea mays\b",
    ],
    "groundnut": [
        r"\bground[\s-]*nut\b", r"\bpeanut\b", r"\bmungphali\b",
        r"\barachis hypogaea\b",
    ],
    "soybean": [
        r"\bsoy\s*beans?\b", r"\bsoya(?:\s+bean)?s?\b", r"\bglycine max\b",
    ],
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
        r"\bbeetles?\b", r"\bbugs?\b", r"\bmites?\b",
        r"\b(?:pest|insect)\s+attack\b",
        r"\bsemiloopers?\b", r"\bdefoliators?\b", r"\btobacco\s+caterpillars?\b",
        r"\bspodoptera\b", r"\bgram\s+pod\s+borers?\b"
    ],
    "disease": [
        r"\bdiseases?\b", r"\bfung(us|al)\b", r"\bblights?\b", r"\bblasts?\b",
        r"\brots?\b", r"\brusts?\b", r"\bspots?\b", r"\bmosaics?\b", r"\bwilts?\b",
        r"\bmildews?\b", r"\byellowing\b", r"\bleaf curl\b", r"\btikka\b",
        r"\bviruses?\b", r"\bymv\b", r"\bmymiv\b", r"\bmymv\b",
        r"\b(?:yellow|brown|black)\s+leaves?\b",
        r"\blesions?\b", r"\bblemishes?\b",
        r"\bleaves?\s+(?:turning|turn|are|look)\s+(?:yellow|brown|black)\b",
        r"\b(?:curling|curled)\s+leaves?\b",
    ],
    "irrigation": [
        r"\birrigat(?:e|es|ed|ing|ion|ions)\b", r"\bwater(?:ed|ing)?\b", r"\bdrought\b", r"\bmoisture\b",
        r"\bdrip\b", r"\bflooding\b", r"\bwaterlog(?:ged|ging)?\b",
        r"\bwater\s+stagnation\b", r"\bdrainage\b", r"\bdry\s+spells?\b",
        r"\bdry\s+season\b", r"\bwater\s+shortage\b",
        r"\bmoist\b",
        r"\balternate\s+wetting\s+and\s+drying\b", r"\bAWD\b",
    ],
    "nutrient_management": [
        r"\bfertiliz(er|ers)\b", r"\bfertilis(er|ers)\b",
        r"\bnutrients?\b", r"\bnutrition(?:al)?\b", r"\burea\b", r"\bnpk\b",
        r"\bdap\b", r"\bpotash\b", r"\bzinc\b", r"\bcompost\b", r"\bdeficiency\b",
        r"\bnitrogen\b", r"\bphosphorus\b", r"\bpotassium\b",
        r"\b(?:plant|crop)\s+food\b", r"\b(?:plant|crop)\s+nutrition\b",
        r"\bfeeding\s+(?:the\s+)?crop\b",
        r"\bwhat\s+(?:should\s+i\s+)?feed\b",
        r"\btop[- ]dress(?:ing)?\b",
    ],
    "weed": [
        r"\bweeds?\b", r"\bweeding\b", r"\bgrasses?\b",
        r"\bherbicides?\b", r"\bweedicides?\b"
    ],
    "cultivation": [
        r"\bsow(ing)?\b", r"\bseed rate\b", r"\bvariet(y|ies)\b", r"\bspacing\b",
        r"\btransplanting\b", r"\bnursery\b", r"\bland prep(aration)?\b",
        r"\bplanting\b", r"\bgrow(?:ing)?\b",
        r"\bcrop establishment\b",
    ],
    "harvesting": [
        r"\bharvest(?:ed|ing)?\b", r"\bpick(?:ed|ing)?\b",
        r"\bthresh(?:ed|ing)?\b", r"\byield\b", r"\bmaturity\b",
        r"\bmature(?:d)?\b", r"\bstorage\b", r"\bripen(?:ing|ed)?\b",
        r"\bdry(?:ing)?\b", r"\bpost[- ]?harvest\b",
        r"\bgrain\s+moisture\b",
    ],
    "weather": [
        r"\brain(?:fall|y|ing)?\b", r"\btemperature\b", r"\bfrost\b",
        r"\bweather\b", r"\bheat\s*wave\b", r"\bhumid(?:ity)?\b",
        r"\bwind(?:y)?\b", r"\bforecast\b", r"\bmonsoon\b",
        r"\bwaterlogged\b", r"\bwaterlogging\b",
    ],
}

STAGE_KEYWORD_PATTERNS = {
    "seedling / nursery": [
        r"\bseedlings?\b", r"\bnurser(?:y|ies)\b", r"\bgermination\b",
        r"\bemergence\b",
    ],
    "vegetative": [
        r"\bvegetative\b", r"\btillering\b", r"\bbranching\b",
        r"\bknee(?:[- ]high)?\s+stage\b", r"\bknee[- ]high\b",
        r"\bv[1-9]\d?\b",
    ],
    "flowering / reproductive": [
        r"\bflowering\b", r"\bbloom(?:ing)?\b", r"\banthesis\b",
        r"\bpanicle\s+initiation\b", r"\bpanicle\b", r"\bsilking\b",
        r"\btasseling\b", r"\bsquaring\b",
    ],
    "boll / pod / grain formation": [
        r"\bboll(?:\s+(?:formation|development|filling|opening))?\b",
        r"\bpod(?:\s+(?:formation|development|filling))?\b",
        r"\bgrain\s+filling\b", r"\bpegging\b",
    ],
    "maturity / harvesting": [
        r"\bmaturity\b", r"\bharvest(?:ing)?\b", r"\bripening\b",
        r"\bmature\b",
    ],
}

_QUERY_SPELLING_CORRECTIONS = {
    "desease": "disease",
    "disese": "disease",
    "fertlizer": "fertilizer",
    "harverst": "harvest",
    "harvsting": "harvesting",
    "irragation": "irrigation",
    "irigating": "irrigating",
    "irigation": "irrigation",
    "irrigaton": "irrigation",
    "nutriant": "nutrient",
    "pestiside": "pesticide",
    "recomendation": "recommendation",
    "recommened": "recommended",
}


class QueryUnderstandingService:
    """Extracts agricultural intent, target crop, and growth stage deterministically."""

    @staticmethod
    def normalize_query_terms(query: str) -> str:
        """Correct a bounded set of frequent farmer-query spelling variants."""
        normalized = re.sub(r"\s+", " ", query or "").strip()
        for misspelling, correction in _QUERY_SPELLING_CORRECTIONS.items():
            normalized = re.sub(
                rf"\b{re.escape(misspelling)}\b",
                correction,
                normalized,
                flags=re.IGNORECASE,
            )
        return normalized

    @staticmethod
    def is_broad_advisory_query(query: str) -> bool:
        """Recognize requests for general crop guidance without forcing one intent."""
        return bool(re.search(
            r"\b(?:available|all|general|various|different)\b.{0,50}"
            r"\b(?:advisories|advice|recommendations|guidance)\b|"
            r"\b(?:advisories|advice|recommendations|guidance)\b.{0,50}"
            r"\b(?:available|related\s+to|for|about)\b|"
            r"\b(?:take\s+care\s+of|care\s+for|overall\s+(?:crop\s+)?"
            r"management|general\s+guidance|crop\s+management|"
            r"what\s+should\s+i\s+do\s+for)\b",
            query,
            re.IGNORECASE,
        ))

    @staticmethod
    def extract_query_crop(query: str) -> Optional[str]:
        """Return the crop explicitly named in the query, if any."""
        crops = QueryUnderstandingService.extract_query_crops(query)
        return crops[0] if crops else None

    @staticmethod
    def extract_query_crops(query: str) -> list[str]:
        """Return distinct supported crops in order of first mention."""
        query_lower = query.lower()
        matches = []
        for crop, patterns in CROP_KEYWORD_PATTERNS.items():
            positions = [
                match.start()
                for pattern in patterns
                if (match := re.search(pattern, query_lower))
            ]
            if positions:
                matches.append((min(positions), crop))
        return [crop for _, crop in sorted(matches)]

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
        stage = self.extract_growth_stage(query) or explicit_stage

        return crop, intent, stage

    @staticmethod
    def extract_growth_stage(query: str) -> Optional[str]:
        """Extract a stage explicitly written in the query."""
        q_lower = QueryUnderstandingService.normalize_query_terms(query).lower()
        for stage_name, patterns in STAGE_KEYWORD_PATTERNS.items():
            if any(re.search(pattern, q_lower) for pattern in patterns):
                return stage_name
        return None

    @staticmethod
    def extract_location(query: str) -> Optional[str]:
        """Extract a probable place following a location preposition."""
        stop_words = {
            "a", "an", "the", "my", "our", "this", "that", "your", "their",
            "field", "fields", "farm", "farms", "crop", "crops", "soil",
            "plant", "plants", "leaf", "leaves", "area", "region",
            "rice", "paddy", "dhan", "cotton", "cotten", "maize", "maiz",
            "kapas", "patti", "corn", "makkai", "makka", "groundnut",
            "peanut", "mungphali", "soybean", "soya",
            "flowering", "blooming", "tillering", "vegetative", "pegging",
            "tassel", "tasseling", "silking", "squaring", "panicle",
            "boll", "bolls", "pod", "pods", "grain", "filling",
            "harvest", "harvesting", "maturity", "mature", "seedling", "nursery",
            "stage", "knee-high", "nutrient", "stress",
            "during", "before", "after", "when", "while", "with", "for",
            "and", "but", "because", "if", "as", "under", "from",
            "dry", "wet", "rainy", "humid", "irrigated", "rainfed",
            "severe", "excessive", "waterlogged", "today", "tomorrow",
            "tonight", "evening", "morning", "affect", "affects",
            "affecting", "make", "makes", "it", "is", "are", "be",
            "will", "would", "could", "should", "can", "may", "might",
            "safe", "unsafe", "spray", "spraying",
        }
        query_text = re.sub(r"\s+", " ", query).strip()
        matches = re.finditer(
            r"(?=\b(?:in|near|around|at|from)\s+"
            r"(?P<place>[A-Za-z][A-Za-z.'-]*(?:\s+[A-Za-z][A-Za-z.'-]*){0,2}))",
            query_text,
            re.IGNORECASE,
        )
        for match in matches:
            place_words = []
            for word in match.group("place").split():
                if word.lower().strip(".,") in stop_words:
                    break
                place_words.append(word.strip(".,"))
            if place_words:
                return " ".join(place_words)
        return None

    @staticmethod
    def extract_intents(query: str) -> list[str]:
        """Return every explicitly detected intent in stable priority order."""
        q_lower = QueryUnderstandingService.normalize_query_terms(query).lower()
        detected = [
            intent
            for intent, patterns in INTENT_KEYWORD_PATTERNS.items()
            if any(re.search(pattern, q_lower) for pattern in patterns)
        ]
        explicit_irrigation = re.search(
            r"\b(?:irrigat\w*|water(?:ed|ing)?|drought|water\s+stress|"
            r"moisture\s+stress|dry\s+spells?|drip|flooding|waterlog\w*|"
            r"water\s+stagnation|drainage|alternate\s+wetting\s+and\s+drying|AWD)\b",
            q_lower,
        )
        post_harvest_context = re.search(
            r"\b(?:grain|seed|kernel|post[- ]?harvest|drying|storage|"
            r"thresh(?:ed|ing)?)\b",
            q_lower,
        )
        explicit_harvest = re.search(
            r"\b(?:harvest(?:ed|ing)?|pick(?:ed|ing)?|maturity|mature|"
            r"ripening|post[- ]?harvest|thresh(?:ed|ing)?)\b",
            q_lower,
        )
        if (
            "irrigation" in detected
            and "harvesting" in detected
            and post_harvest_context
            and not explicit_irrigation
        ):
            detected.remove("irrigation")
        elif (
            "irrigation" in detected
            and "harvesting" in detected
            and explicit_irrigation
            and not explicit_harvest
        ):
            detected.remove("harvesting")
        return detected or ["general"]

    @staticmethod
    def extract_disease_terms(query: str) -> list[str]:
        """Return specific disease aliases without collapsing YMV into generic mosaic."""
        query_lower = re.sub(
            r"\s+",
            " ",
            QueryUnderstandingService.normalize_query_terms(query)
            .lower()
            .replace("-", " "),
        )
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
            ("blast", r"\bblasts?\b"),
            ("tikka", r"\btikka\b"),
            ("blight", r"\bblights?\b"),
            ("rust", r"\brusts?\b"),
            ("wilt", r"\bwilts?\b"),
            ("mildew", r"\bmildews?\b"),
            ("rot", r"\brots?\b"),
            ("smut", r"\bsmuts?\b"),
            ("anthracnose", r"\banthracnose\b"),
            ("cercospora", r"\bcercospora\b"),
            ("damping off", r"\bdamping\s+off\b"),
            ("leaf spot", r"\b(?:leaf\s+spots?|spots?\s+on\s+leaves?)\b"),
            ("brown spot", r"\bbrown\s+spots?\b"),
            ("leaf curl", r"\bleaf\s+curls?\b"),
            ("mosaic", r"\bmosaics?\b"),
        )
        matched = [
            term
            for term, pattern in disease_terms
            if re.search(pattern, query_lower)
        ]
        if "tikka" in matched:
            return [term for term in matched if term != "leaf spot"]
        return matched

    @staticmethod
    def extract_pest_terms(query: str) -> list[str]:
        """Return named pest aliases, including common plural and spacing variants."""
        query_lower = re.sub(
            r"\s+",
            " ",
            QueryUnderstandingService.normalize_query_terms(query).lower(),
        )
        patterns = (
            ("bollworm", r"\bbollworms?\b"),
            ("whitefly", r"\bwhitefl(?:y|ies)\b"),
            ("aphid", r"\baphids?\b"),
            ("thrips", r"\bthrips?\b"),
            ("jassid", r"\bjassids?\b"),
            ("armyworm", r"\barmyworms?\b"),
            ("stem borer", r"\bstem\s+borers?\b"),
            ("borer", r"\bborers?\b"),
            ("leafhopper", r"\bleafhoppers?\b"),
            ("leaf folder", r"\bleaf\s+folders?\b"),
            ("caterpillar", r"\bcaterpillars?\b"),
            ("mealybug", r"\bmealybugs?\b"),
            ("mite", r"\bmites?\b"),
            ("weevil", r"\bweevils?\b"),
            ("beetle", r"\bbeetles?\b"),
            ("planthopper", r"\bplanthoppers?\b"),
            ("hopper", r"\bhoppers?\b"),
            ("bug", r"\bbugs?\b"),
            ("grub", r"\bgrubs?\b"),
            ("pink bollworm", r"\bpink\s+bollworms?\b"),
            ("semilooper", r"\bsemiloopers?\b"),
            ("defoliator", r"\bdefoliators?\b"),
            ("defoliating caterpillar", r"\bdefoliating\s+caterpillars?\b"),
            ("tobacco caterpillar", r"\btobacco\s+caterpillars?\b"),
            ("spodoptera", r"\bspodoptera\b"),
            ("gram pod borer", r"\bgram\s+pod\s+borers?\b"),
        )
        matched = [
            term for term, pattern in patterns
            if re.search(pattern, query_lower)
            and term != "bug"
        ]
        aliases = list(matched)

        def add_aliases(*terms: str) -> None:
            for term in terms:
                if term not in aliases:
                    aliases.append(term)

        if "aphid" in matched:
            add_aliases("aphids")
        if "whitefly" in matched:
            add_aliases("whiteflies")
        if "planthopper" in matched:
            add_aliases("planthoppers")
        if re.search(r"\bbrown\s+planthoppers?\b", query_lower):
            add_aliases("planthopper", "planthoppers", "brown plant hopper")
        if "semilooper" in matched:
            add_aliases("semiloopers")
        if "defoliator" in matched:
            add_aliases("defoliators")
        if "defoliating caterpillar" in matched:
            add_aliases("defoliating caterpillars")
        return aliases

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
        normalized = re.sub(
            r"\s+",
            " ",
            QueryUnderstandingService.normalize_query_terms(query)
            .lower()
            .replace("-", " "),
        ).strip()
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

    @staticmethod
    def expanded_retrieval_query(
        query: str,
        crop: str,
        intents: list[str],
    ) -> str:
        """Build one bounded fallback query using crop and recognized intent terms."""
        intent_terms = {
            "disease": "disease symptoms identification prevention management",
            "pest": "pest insect monitoring integrated management control",
            "irrigation": (
                "irrigation water management soil moisture dry spell "
                "critical crop growth stages"
            ),
            "nutrient_management": (
                "crop nutrition fertilizer fertiliser NPK nitrogen phosphorus "
                "potassium application"
            ),
            "weed": "weed management weeds herbicide hand weeding intercultivation",
            "cultivation": (
                "crop cultivation planting sowing seed rate variety spacing "
                "land preparation"
            ),
            "harvesting": (
                "harvesting maturity picking threshing post-harvest drying storage"
            ),
            "weather": (
                "weather advisory rainfall forecast temperature drought drainage"
            ),
        }
        selected_terms = " ".join(
            intent_terms.get(intent, "")
            for intent in intents
            if intent != "general"
        )
        if not selected_terms:
            selected_terms = "agricultural management advisory crop growth"
        normalized_query = QueryUnderstandingService.normalize_query_terms(query)
        return " ".join(
            part
            for part in (crop, selected_terms, normalized_query)
            if part
        )


query_service = QueryUnderstandingService()
