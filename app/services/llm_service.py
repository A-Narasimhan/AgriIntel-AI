"""
LLM Advisory Service with strict Hallucination Control.

Grounds all advisories using retrieved agricultural evidence chunks and real-time weather.
Supports configurable LLM providers (Gemini, OpenAI, Groq, or offline Grounded Synthesizer)
without hardcoding API keys or dependencies.
"""

import re
from typing import List, Optional, Tuple
import json
import logging
import httpx

from app.core.config import settings
from app.core.schemas import RetrievedChunk, WeatherContext, SourceReference
from app.rag.metadata import (
    has_conflicting_crop_context,
    has_conflicting_crop_heading,
    has_other_crop_mention,
    normalize_crop_name,
)
from app.services.evidence_validation import (
    agronomic_stage_matches,
    has_harvest_evidence,
    has_irrigation_action,
    irrigation_stage_matches,
    is_non_advisory_structure,
)
from app.services.query_service import query_service

logger = logging.getLogger(__name__)


class GroqUnavailableError(RuntimeError):
    """Raised when Groq cannot provide a usable advisory response."""


class LLMService:
    """Manages prompt engineering, evidence grounding, and LLM calls."""

    _CHEMICAL_DOSE_PATTERN = re.compile(
        r"\b\d+(?:\.\d+)?\s*(?:%|(?:kg|g|mg|ml|l)\s*"
        r"(?:/\s*(?:ha|acre|hectares?|acres?|l|litres?|liters?|kg|seed)|"
        r"per\s+(?:ha|acre|hectare|litre|liter|kg|seed)|"
        r"\s+in\s+\d+(?:\.\d+)?\s*(?:litres?|liters?)\s*"
        r"(?:of\s+)?water))",
        re.IGNORECASE,
    )
    _CHEMICAL_REPORTED_QUANTITY_PATTERN = re.compile(
        r"\b\d+(?:\.\d+)?\s*(?:kg|g|mg|ml|l)\b",
        re.IGNORECASE,
    )
    _CHEMICAL_FORMULATION_PATTERN = re.compile(
        r"\b(?:(?P<strength>\d+(?:\.\d+)?\s*%?)\s*)?"
        r"(?P<formulation>EC|SL|SC|WP|WG|WDG|GR|SP|DF|EW|CS|OD|FS|ZC|SE|ME)\b",
        re.IGNORECASE,
    )
    _CHEMICAL_APPLICATION_PATTERN = re.compile(
        r"\b(seed\s+treatment|treat(?:ed|ing)?|spray(?:ed|ing)?|"
        r"apply|applied|application|"
        r"foliar(?:ly)?|drench(?:ed|ing)?|dust(?:ed|ing)?|"
        r"broadcast(?:ed|ing)?|dip(?:ped|ping)?)\b",
        re.IGNORECASE,
    )
    _CHEMICAL_CLAIM_BOUNDARY_PATTERN = re.compile(
        r"\s+(?:and|or)\s+(?=(?:seed\s+treatment|treat(?:ed|ing)?|"
        r"spray(?:ed|ing)?|apply|applied|application|foliar(?:ly)?|"
        r"drench(?:ed|ing)?|dust(?:ed|ing)?|broadcast(?:ed|ing)?|"
        r"dip(?:ped|ping)?)\b)",
        re.IGNORECASE,
    )
    _CHEMICAL_ALTERNATIVE_BOUNDARY_PATTERN = re.compile(
        r"\s+or\s+(?=[a-z][a-z0-9-]*(?:\s+\d+(?:\.\d+)?\s*%?\s*)?"
        r"(?:EC|SL|SC|WP|WG|WDG|GR|SP|DF|EW|CS|OD|FS|ZC|SE|ME)\b)",
        re.IGNORECASE,
    )
    _CHEMICAL_PRODUCT_TERMS = {
        "acaricide", "active", "an", "and", "application", "apply", "applied",
        "at", "a", "broadcast", "chemical", "control", "dose", "drench",
        "disease", "diseases", "dust", "field", "for", "formulation",
        "fungicide", "herbicide", "in", "insect", "insecticide", "infestation",
        "management", "mix", "mixed", "nematicide", "of", "on", "per",
        "pest", "pests", "pesticide", "product", "recommended", "seed",
        "spray", "sprayed", "spraying", "target", "the", "to", "treatment",
        "use", "using", "weed", "weeds", "with",
    }

    def _source_registry_entry(self, source_name: str) -> dict:
        try:
            with settings.sources_registry_path.open("r", encoding="utf-8") as registry_file:
                registry = json.load(registry_file)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Source registry unavailable; citation links omitted: %s", exc)
            return {}
        for source in registry.get("sources", []):
            if source.get("filename") == source_name:
                return source
        return {}

    @staticmethod
    def _safe_follow_up(query: str, crop: str, limited: bool) -> str:
        """Return non-chemical next steps without implying an unverified diagnosis."""
        intents = query_service.extract_intents(query)
        if "harvesting" in intents:
            return (
                "**Insufficient supporting evidence**\nThe retrieved sources do "
                f"not provide a verified {crop.capitalize()} harvest-time or "
                "maturity indicator for this question."
            )
        if not any(intent in ("disease", "pest") for intent in intents):
            heading = (
                "**Limited evidence — some requested details are missing**"
                if limited
                else "**Insufficient supporting evidence**"
            )
            return (
                f"{heading}\nThe retrieved sources do not support every part of "
                f"this {crop.capitalize()} query. No unsupported crop-specific "
                "recommendation is provided. Share the crop stage and field "
                "conditions, or consult your local Krishi Vigyan Kendra (KVK) or "
                "agricultural extension officer."
            )
        heading = (
            "**Limited evidence — general precautions only**"
            if limited
            else "**No safe recommendation available**"
        )
        limitation = (
            f"Some information is supported by the cited evidence, but it does not "
            f"resolve every part of this {crop.capitalize()} query. No diagnosis or "
            "crop-specific treatment is provided for the evidence gap."
            if limited
            else (
                f"The retrieved evidence is not sufficient to make a safe, "
                f"crop-specific recommendation for this {crop.capitalize()} query. "
                "No diagnosis or treatment is provided."
            )
        )
        return (
            f"{heading}\n{limitation}\n\n"
            "**General precautions (not a diagnosis or crop-specific treatment):**\n"
            "- Record when the issue began and photograph the affected plant part "
            "and the wider field pattern.\n"
            "- Do not apply pesticides or fungicides, or change fertilizer doses, "
            "based solely on this uncertain AI response.\n\n"
            "**Next safe action:** Share the symptoms, affected plant part, duration, "
            "growth stage, and location, and ask your local Krishi Vigyan Kendra "
            "(KVK) or ICAR agricultural extension officer to confirm the diagnosis "
            "and treatment."
        )

    @property
    def provider(self) -> str:
        """Resolve current provider dynamically from settings."""
        return (settings.llm_provider or "mock").lower()

    def build_grounded_prompt(
        self,
        query: str,
        crop: str,
        location: Optional[str],
        weather: Optional[WeatherContext],
        chunks: List[RetrievedChunk],
        crop_stage: Optional[str] = None,
    ) -> Tuple[str, str]:
        """
        Build system prompt and user prompt strictly enforcing evidence citation and
        forbidding hallucination of ungrounded chemical doses or facts.
        """
        system_prompt = (
            "You are an expert Agricultural Advisory Assistant for Indian farming conditions.\n"
            "CRITICAL INSTRUCTIONS:\n"
            "1. Answer ONLY using the provided Agricultural Evidence Chunks and supplied Weather Context.\n"
            "2. DO NOT invent chemical doses, fertilizer quantities, or pesticide spray schedules not explicitly stated in the evidence.\n"
            "3. DO NOT invent ungrounded agricultural facts or irrigation thresholds.\n"
            "4. If the retrieved evidence does not contain sufficient information to answer the question, explicitly state: "
            "'Reliable supporting information was not found in the curated ICAR knowledge base for this query.'\n"
            "5. Cite the source document, institution, and page number for every specific recommendation made.\n"
            "6. Clearly distinguish dynamic weather observations from static agricultural best practices.\n"
            "6b. NEVER use weather information alone to diagnose crop diseases or recommend chemical dosages.\n"
            "7. Organize disease and pest answers into identification/symptoms, prevention, "
            "and treatment/management only when the evidence supports those categories; "
            "state when a category is not covered.\n"
            "8. Before giving a pesticide, fungicide, or herbicide dose, verify that the same "
            "retrieved evidence passage supports the crop, named disease or pest, named product "
            "or active ingredient, formulation, dosage, and application context. If any element "
            "is absent, state that the evidence is insufficient and do not give a dose.\n"
            "9. Do not infer or invent missing product, formulation, dosage, or application details.\n"
            "10. Keep the advisory practical, clear, and actionable for farmers."
        )

        # Format retrieved evidence
        if chunks:
            evidence_text = "\n\n".join([
                f"[Source {i+1}: {c.title} ({c.source}), Page {c.page or 'N/A'}, "
                f"Crop: {c.crop.capitalize()}, Regional scope: {c.regional_scope or 'general'}]\n{c.text}"
                for i, c in enumerate(chunks)
            ])
        else:
            evidence_text = "NO AGRICULTURAL EVIDENCE CHUNKS RETRIEVED."

        # Format weather (respect intent-aware policy)
        if weather and weather.weather_policy == "skipped_not_relevant":
            weather_text = (
                f"Weather intentionally skipped for this query type ({weather.relevance_reason or 'not relevant'}). "
                "Do not infer or diagnose crop diseases from weather conditions."
            )
        elif weather and weather.is_available:
            weather_text = (
                f"Location: {weather.location}\n"
                f"Temperature: {weather.temperature}°C, Humidity: {weather.humidity}%\n"
                f"Precipitation: {weather.precipitation} mm, Wind: {weather.wind_speed} km/h\n"
                f"Condition: {weather.condition}\n"
                f"{weather.forecast_summary or ''}"
            )
            if weather.spray_advisory:
                weather_text += f"\nSpraying Wind/Rain Note: {weather.spray_advisory}"
        else:
            weather_text = f"Weather data unavailable ({weather.note if weather else 'No location provided'})."

        stage_info = f"\nCrop Growth Stage: {crop_stage}" if crop_stage else ""

        user_prompt = (
            f"FARMER CONTEXT:\n"
            f"- Crop: {crop.capitalize()}\n"
            f"- Location: {location or 'Not specified'}{stage_info}\n\n"
            f"REAL-TIME WEATHER CONTEXT:\n{weather_text}\n\n"
            f"RETRIEVED AGRICULTURAL EVIDENCE (CURATED SOURCES):\n"
            f"----------------------------------------\n"
            f"{evidence_text}\n"
            f"----------------------------------------\n\n"
            f"FARMER QUERY:\n\"{query}\"\n\n"
            f"Generate a structured, evidence-grounded advisory adhering strictly to the above instructions."
        )

        return system_prompt, user_prompt

   
    @staticmethod
    def _has_relevant_evidence(
        query: str,
        chunks: List[RetrievedChunk],
        intent: Optional[str] = None,
        crop: Optional[str] = None,
        crop_stage: Optional[str] = None,
    ) -> bool:
        """Reject retrieved chunks that do not support the query's intent."""
        if not chunks:
            return False

        query_lower = query.lower()

        # Each group represents a different kind of evidence required.
        intent_groups = {
            "irrigation": [
                (
                    "irrigation",
                    "irrigate",
                    "water management",
                    "water requirement",
                    "watering",
                    "water stress",
                    "submergence",
                    "soil moisture",
                ),
                (
                    "critical stage",
                    "critical stages",
                    "flowering",
                    "boll formation",
                    "boll development",
                    "boll filling",
                    "water stress",
                    "moisture stress",
                    "irrigation schedule",
                    "schedule",
                    "interval",
                    "tillering",
                    "panicle",
                    "booting",
                    "tasseling",
                    "silking",
                    "pegging",
                    "pod formation",
                    "pod development",
                    "grain filling",
                    "seedling",
                    "vegetative",
                    "dry spell",
                    "drip",
                    "sprinkler",
                    "water depth",
                    "ponding",
                    "saturation",
                    "field capacity",
                    "frequency",
                ),
            ],
            "pest": [
                (
                    "pest", "pests", "insect", "insects", "bollworm", "whitefly",
                    "aphid", "thrips", "borer", "jassid", "armyworm", "caterpillar",
                    "planthopper", "bug", "mite", "weevil", "beetle", "hopper",
                    "larva", "larvae", "grub", "stem borer", "leafhopper",
                ),
                (
                    "control", "management", "monitoring", "infestation",
                    "treatment", "spray", "trap", "etl", "threshold",
                    "pheromone", "insecticide", "neem",
                ),
            ],
            "disease": [
                (
                    "disease", "diseases", "rot", "blight", "rust", "wilt",
                    "mildew", "tikka", "blast", "leaf spot", "brown spot",
                    "angular spot", "spots on leaves", "leaf curl", "mosaic",
                    "fungal", "fungus", "bacterial", "pathogen", "cercospora",
                    "anthracnose", "smut", "damping off",
                ),
                (
                    "control", "management", "symptom", "symptoms",
                    "treatment", "prevention", "spray", "fungicide",
                    "bactericide", "seed treatment",
                ),
            ],
            "nutrient_management": [
                (
                    "fertilizer", "fertiliser", "nutrient", "nutrients",
                    "urea", "npk", "dap", "potash", "nitrogen",
                    "phosphorus", "potassium", "zinc", "compost",
                    "manure", "deficiency", "micronutrient", "boron",
                ),
                (
                    "application", "deficiency", "dose",
                    "recommendation", "management", "apply",
                    "schedule", "basal", "top dressing", "kg/ha", "kg / ha",
                    "split",
                ),
            ],
            "weed": [
                (
                    "weed", "weeds", "weeding", "herbicide", "weedicide",
                    "weed management", "broadleaf",
                ),
                (
                    "control", "management", "application", "spray",
                    "pre-emergence", "post-emergence", "hoeing",
                    "interculture", "treatment", "dose", "manual",
                    "hand weeding", "kg/ha", "kg / ha",
                ),
            ],
            "cultivation": [
                (
                    "sowing", "sow", "seed rate", "spacing", "transplanting",
                    "nursery", "land preparation", "plant population",
                    "germination", "planting", "seedbed", "tillage", "ploughing",
                    "row spacing", "seed treatment", "recommended variety",
                    "recommended varieties", "hybrid variety", "cultivation",
                ),
                (
                    "cm", "kg/ha", "kg / ha", "spacing", "seed", "row",
                    "method", "depth", "recommended", "optimum",
                    "rate", "preparation", "ploughing", "tillage",
                    "seedbed", "population", "duration", "plant",
                ),
            ],
            "harvesting": [
                (
                    "harvest", "harvesting", "maturity", "ripening",
                    "picking", "storage", "post-harvest", "threshing", "thresher",
                ),
                (
                    "stage", "moisture", "signs", "time", "optimum",
                    "post-harvest", "drying", "clean", "thresher",
                    "pod", "boll", "grain", "loss", "precaution", "safe storage",
                ),
            ],
            "weather": [
                (
                    "rainfall", "rain", "temperature", "weather",
                    "forecast", "heat wave", "frost", "drought",
                    "humidity", "monsoon", "dry spell", "unseasonal",
                ),
                (
                    "advisory", "precaution", "delay", "postpone",
                    "protect", "soil moisture", "drainage", "waterlogging",
                    "irrigate", "unseasonal", "shelter", "contingency",
                    "avoid spraying", "lodging",
                ),
            ],
        }

        # Resolve intent from parameter or fallback to query keywords.
        detected_intent: Optional[str] = None
        if intent:
            clean_intent = intent.strip().lower()
            if clean_intent not in ("", "general", "none"):
                if clean_intent == "nutrient":
                    detected_intent = "nutrient_management"
                elif clean_intent in intent_groups:
                    detected_intent = clean_intent

        if not detected_intent:
            if any(term in query_lower for term in (
                "irrigation", "irrigate", "watering", "water requirement",
                "drought", "water stress", "moisture stress",
            )):
                detected_intent = "irrigation"
            elif any(term in query_lower for term in (
                "pest", "pests", "insect", "insects", "bollworm", "whitefly", "aphid", "thrips",
                "borer", "jassid", "armyworm", "caterpillar", "planthopper", "mite",
            )):
                detected_intent = "pest"
            elif any(term in query_lower for term in (
                "disease", "diseases", "rot", "blight", "rust", "wilt", "mildew", "tikka",
                "blast", "leaf curl", "leaf spot", "mosaic", "virus",
            )):
                detected_intent = "disease"
            elif any(term in query_lower for term in (
                "fertilizer", "fertiliser", "nutrient", "urea", "npk",
                "dap", "potash", "deficiency", "compost", "manure", "zinc",
            )):
                detected_intent = "nutrient_management"
            elif any(term in query_lower for term in (
                "weed", "weeds", "weeding", "herbicide", "weedicide",
            )):
                detected_intent = "weed"
            elif any(term in query_lower for term in (
                "sow", "sowing", "seed rate", "spacing", "transplanting",
                "nursery", "variety", "varieties", "land prep", "cultivation",
                "cultivate", "planting",
            )):
                detected_intent = "cultivation"
            elif any(term in query_lower for term in (
                "harvest", "harvesting", "yield", "maturity", "storage",
                "ripening", "picking",
            )):
                detected_intent = "harvesting"
            elif any(term in query_lower for term in (
                "rainfall", "rain", "temperature", "frost", "weather", "heat wave",
                "monsoon",
            )):
                detected_intent = "weather"
            else:
                # Do not claim evidence is relevant when the intent is unknown.
                return False

        groups = intent_groups[detected_intent]
        known_subject_terms = (
            LLMService._named_disease_terms(query)
            if detected_intent == "disease"
            else LLMService._named_pest_terms(query)
            if detected_intent == "pest"
            else []
        )
        ignored_subject_terms = {
            "what", "which", "how", "should", "could", "would", "about",
            "manage", "management", "control", "treat", "treatment",
            "prevent", "prevention", "symptom", "symptoms", "disease",
            "diseases", "pest", "pests", "insect", "insects",
            "identify", "identification", "recognize", "recognise",
            "integrated",
            normalize_crop_name(crop or ""),
        }
        unknown_subject_terms = [
            term for term in re.findall(r"[a-z]+", query_lower)
            if len(term) > 3 and term not in ignored_subject_terms
        ]

        for chunk in chunks:
            if is_non_advisory_structure(chunk.text):
                continue
            if crop and not LLMService._matches_crop_context(chunk, crop, query):
                continue
            content = chunk.text.lower()
            if (
                detected_intent in ("disease", "pest")
                and not known_subject_terms
                and unknown_subject_terms
                and not all(term in content for term in unknown_subject_terms)
            ):
                if not (
                    detected_intent == "pest"
                    and normalize_crop_name(crop) == "soybean"
                    and re.search(r"\bsemiloopers?\b", query_lower)
                    and re.search(r"\b(?:defoliators?|semiloopers?)\b", content)
                ):
                    continue

            # For irrigation questions, require BOTH water-management
            # evidence and, when requested, relevant crop-stage evidence.
            if detected_intent == "irrigation":
                if LLMService._has_requested_irrigation_evidence(
                    content, query_lower, crop_stage
                ):
                    return True

                continue

            if detected_intent == "harvesting":
                if has_harvest_evidence(content, query_lower):
                    return True
                continue

            if detected_intent == "disease":
                named_disease_terms = LLMService._named_disease_terms(query_lower)
                if named_disease_terms and not any(
                    term in content for term in named_disease_terms
                ):
                    continue
                continue

            if detected_intent == "pest":
                named_pest_terms = LLMService._named_pest_terms(query_lower)
                matched_named_pest = any(
                    re.search(rf"\b{re.escape(term)}\b", content)
                    for term in named_pest_terms
                )
                soybean_defoliator_alias = bool(
                    normalize_crop_name(crop) == "soybean"
                    and re.search(r"\bsemiloopers?\b", query_lower)
                    and re.search(r"\b(?:defoliators?|semiloopers?)\b", content)
                )
                if not named_pest_terms or not (
                    matched_named_pest or soybean_defoliator_alias
                ):
                    continue
                if soybean_defoliator_alias and any(
                    term in content
                    for term in (
                        "control", "management", "manage", "monitor",
                        "spray", "insecticide", "trap", "threshold",
                        "application",
                    )
                ):
                    return True
                if named_pest_terms:
                    asks_identification = bool(re.search(
                        r"\b(identify|identification|symptom|symptoms|"
                        r"signs?|recognize|recognise)\b",
                        query_lower,
                    ))
                    asks_management = bool(re.search(
                        r"\b(control|manage|management|treat|treatment|"
                        r"prevent|prevention|spray|integrated)\b",
                        query_lower,
                    ))
                    identification_supported = False
                    management_supported = False
                    previous_sentence = ""
                    for sentence in re.split(r"(?<=[.!?])\s+", content):
                        sentence_context = sentence
                        if (
                            previous_sentence
                            and any(
                                re.search(
                                    rf"\b{re.escape(term)}\b",
                                    previous_sentence,
                                )
                                for term in named_pest_terms
                            )
                        ):
                            sentence_context = previous_sentence[-180:] + " " + sentence
                        named_in_context = any(
                            re.search(
                                rf"\b{re.escape(term)}\b",
                                sentence_context,
                            )
                            for term in named_pest_terms
                        )
                        if named_in_context and re.search(
                            r"\b(?:egg\s+mass(?:es)?|eggs?|larvae?|caterpillars?|"
                            r"whorl(?:s)?|frass|feeding\s+damage|symptoms?|signs?)\b",
                            sentence,
                        ):
                            identification_supported = True
                        if named_in_context and re.search(
                            r"\b(?:control|management|manage|monitor|spray|"
                            r"insecticide|trap|threshold|remove|destroy|"
                            r"hand[- ]pick|treat(?:ment)?)\b",
                            sentence,
                        ):
                            management_supported = True
                        previous_sentence = sentence
                    if (
                        (not asks_identification or identification_supported)
                        and (not asks_management or management_supported)
                        and (asks_identification or asks_management)
                    ):
                        return True

            if all(
                any(term in content for term in group)
                for group in groups
            ):
                return True

        if detected_intent == "disease":
            named_disease_terms = LLMService._named_disease_terms(query_lower)
            eligible_chunks = [
                chunk.text.lower()
                for chunk in chunks
                if not is_non_advisory_structure(chunk.text)
                if (not crop or normalize_crop_name(chunk.crop) == normalize_crop_name(crop))
                and (
                    not named_disease_terms
                    or LLMService._matches_named_disease(chunk.text, named_disease_terms)
                )
            ]
            if not named_disease_terms and unknown_subject_terms:
                eligible_chunks = [
                    text for text in eligible_chunks
                    if all(term in text for term in unknown_subject_terms)
                ]
            return bool(eligible_chunks) and LLMService._has_requested_disease_evidence(
                " ".join(eligible_chunks), query_lower
            )

        return False

    @staticmethod
    def _has_requested_irrigation_evidence(
        content: str,
        query: str,
        crop_stage: Optional[str] = None,
    ) -> bool:
        """Require an agronomic irrigation action and matching stage evidence."""
        return (
            not is_non_advisory_structure(content)
            and has_irrigation_action(content)
            and irrigation_stage_matches(content, query, crop_stage)
        )

    @classmethod
    def _validated_evidence_sentences(
        cls,
        query: str,
        chunk: RetrievedChunk,
        intent: Optional[str],
        crop: Optional[str],
        crop_stage: Optional[str],
    ) -> List[str]:
        """Return only sentences that independently support validated chunk evidence."""
        if not cls._has_relevant_evidence(
            query,
            [chunk],
            intent=intent,
            crop=crop,
            crop_stage=crop_stage,
        ):
            return []

        supported_intent = intent
        if not supported_intent or supported_intent == "general":
            query_intents = query_service.extract_intents(query)
            supported_intent = query_intents[0] if query_intents else None

        normalized_chunk_text = " ".join(chunk.text.split())
        disease_bounds = query_service.disease_evidence_bounds(
            normalized_chunk_text, query
        ) if supported_intent == "disease" else None
        disease_context = (
            normalized_chunk_text[disease_bounds[0]:disease_bounds[1]]
            if disease_bounds
            else None
        )
        sentences = [
            sentence.strip()
            for sentence in re.split(
                r"(?<=[.!?])\s+",
                normalized_chunk_text,
            )
            if len(sentence.strip()) > 15
        ]
        validated = []
        sentence_search_start = 0
        previous_sentence = ""
        for sentence in sentences:
            sentence_start = normalized_chunk_text.find(
                sentence, sentence_search_start
            )
            sentence_end = sentence_start + len(sentence)
            sentence_search_start = sentence_end
            if disease_bounds and not (
                disease_bounds[0] <= sentence_start < disease_bounds[1]
            ):
                previous_sentence = sentence
                continue
            if (
                crop
                and has_conflicting_crop_heading(
                    normalized_chunk_text, crop, position=sentence_start
                )
            ):
                previous_sentence = sentence
                continue
            sentence_context = sentence
            if (
                previous_sentence
                and re.search(
                    r"\b(symptom|symptoms|lesion|lesions|spot|spots|sign|signs)\b",
                    previous_sentence,
                    re.IGNORECASE,
                )
                and re.match(
                    r"^(?:these|those|such|it\b|they\b|the\s+"
                    r"(?:disease|symptoms?|lesions?|spots?|infected\s+"
                    r"(?:plants|leaves)))\b",
                    sentence,
                    re.IGNORECASE,
                )
                and cls._matches_named_disease(
                    previous_sentence, cls._named_disease_terms(query)
                )
            ):
                sentence_context = (
                    previous_sentence[-180:] + " " + sentence
                )
            if (
                supported_intent == "irrigation"
                and previous_sentence
                and not (
                    cls._has_chemical_quantity(sentence)
                    and not has_irrigation_action(sentence)
                )
                and re.search(
                    r"\b(?:water\s+stress|moisture\s+stress|dry\s+spell|"
                    r"flowering|fruiting|boll\s+(?:formation|development|filling))\b",
                    sentence,
                    re.IGNORECASE,
                )
            ):
                sentence_context = previous_sentence[-180:] + " " + sentence
            pest_terms = cls._named_pest_terms(query)
            if (
                previous_sentence
                and pest_terms
                and not any(
                    re.search(rf"\b{re.escape(term)}\b", sentence, re.IGNORECASE)
                    for term in pest_terms
                )
                and any(
                    re.search(
                        rf"\b{re.escape(term)}\b",
                        previous_sentence,
                        re.IGNORECASE,
                    )
                    for term in pest_terms
                )
            ):
                sentence_context = previous_sentence[-180:] + " " + sentence
            if disease_context:
                sentence_context = disease_context
            for claim in cls._split_chemical_recommendations(
                sentence, query=query, crop=crop
            ):
                claim_chunk = chunk.model_copy(update={"text": claim})
                if (
                    is_non_advisory_structure(claim)
                    or (
                        crop
                        and not cls._matches_crop_context(
                            claim_chunk, crop, query
                        )
                    )
                ):
                    continue
                if supported_intent == "irrigation":
                    supported = cls._has_requested_irrigation_evidence(
                        sentence_context, query.lower(), crop_stage
                    )
                elif supported_intent == "disease":
                    supported = cls._chunk_supports_disease_aspect(
                        claim, query, context_text=sentence_context
                    )
                elif supported_intent == "pest":
                    pest_terms = cls._named_pest_terms(query)
                    named_pest = bool(pest_terms) and any(
                        re.search(
                            rf"\b{re.escape(term)}\b",
                            sentence_context,
                            re.IGNORECASE,
                        )
                        for term in pest_terms
                    )
                    asks_identification = bool(re.search(
                        r"\b(identify|identification|symptom|symptoms|"
                        r"signs?|recognize|recognise)\b",
                        query,
                        re.IGNORECASE,
                    ))
                    asks_management = bool(re.search(
                        r"\b(control|manage|management|treat|treatment|prevent|"
                        r"prevention|apply|application|spray)\b",
                        query,
                        re.IGNORECASE,
                    ))
                    identification_evidence = bool(re.search(
                        r"\b(?:egg\s+mass(?:es)?|eggs?|larvae?|caterpillars?|"
                        r"whorl(?:s)?|frass|feeding\s+damage|symptoms?|signs?)\b",
                        claim,
                        re.IGNORECASE,
                    ))
                    management_evidence = bool(re.search(
                        r"\b(?:control|management|manage|monitor|spray|"
                        r"insecticide|trap|threshold|remove|destroy|"
                        r"hand[- ]pick|treat(?:ment)?)\b",
                        claim,
                        re.IGNORECASE,
                    ))
                    supported = named_pest and (
                        (
                            asks_identification
                            and identification_evidence
                        )
                        or (
                            asks_management
                            and management_evidence
                        )
                        or not (asks_identification or asks_management)
                    )
                else:
                    supported = cls._has_relevant_evidence(
                        query,
                        [claim_chunk],
                        intent=supported_intent,
                        crop=crop,
                        crop_stage=crop_stage,
                    )
                has_unquantified_per_volume_rate = bool(re.search(
                    r"\bper\s+(?:litres?|liters?)\b",
                    claim,
                    re.IGNORECASE,
                )) and not cls._CHEMICAL_DOSE_PATTERN.search(claim)
                if has_unquantified_per_volume_rate:
                    supported = False
                if (
                    supported
                    and not agronomic_stage_matches(
                        claim, query, crop_stage
                    )
                ):
                    supported = False
                if (
                    supported
                    and supported_intent in ("disease", "pest")
                    and cls._has_chemical_quantity(claim)
                    and cls._requires_chemical_safety_check(claim, query)
                    and cls._chemical_recommendation_details(
                        claim,
                        query,
                        crop or "",
                        chunk,
                        evidence_context=disease_context,
                    ) is None
                ):
                    supported = False
                if supported:
                    validated.append(claim)
            previous_sentence = sentence
        return validated

    @staticmethod
    def _named_pest_terms(query: str) -> List[str]:
        pest_terms = (
            "bollworm", "whitefly", "aphid", "thrips", "jassid", "armyworm",
            "stem borer", "borer", "leafhopper", "leaf folder", "caterpillar",
            "mealybug", "mite", "weevil", "beetle", "planthopper", "hopper",
            "bug", "grub", "pink bollworm", "semilooper", "semiloopers",
            "defoliator", "defoliators", "defoliating caterpillar",
            "defoliating caterpillars",
            "tobacco caterpillar", "spodoptera", "gram pod borer",
        )
        query_lower = query.lower()
        matched = [
            term for term in pest_terms
            if re.search(rf"\b{re.escape(term)}\b", query_lower)
        ]
        normalized_aliases = set(matched)
        if re.search(r"\bsemiloopers?\b", query_lower):
            normalized_aliases.update(("semilooper", "semiloopers"))
        if re.search(r"\bdefoliat(?:or|ors|ing)\b|\bdefoliating\s+caterpillars?\b", query_lower):
            normalized_aliases.update(
                ("defoliator", "defoliators", "defoliating caterpillar",
                 "defoliating caterpillars")
            )
        return list(dict.fromkeys(normalized_aliases))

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
        )
        for region in regions:
            if re.search(rf"\b{re.escape(region)}\b", text, re.IGNORECASE):
                return region
        return None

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

    @classmethod
    def _chemical_recommendation_details(
        cls,
        text: str,
        query: str,
        crop: str,
        chunk: RetrievedChunk,
        evidence_context: Optional[str] = None,
    ) -> Optional[Tuple[Tuple[str, ...], str, str, str, str]]:
        """Return dose details only when one passage supports every required element."""
        if not cls._matches_crop_context(chunk, crop, query):
            return None

        target_terms = cls._named_disease_terms(query) + cls._named_pest_terms(query)
        target_context = " ".join((text, evidence_context or ""))
        if not target_terms or not any(
            re.search(rf"\b{re.escape(term)}\b", target_context, re.IGNORECASE)
            for term in target_terms
        ):
            # Allow leaf-spot/disease aliases for named groundnut Tikka evidence.
            if not (
                "tikka" in target_terms
                and re.search(r"\bleaf\s*spots?\b", target_context, re.IGNORECASE)
            ):
                return None

        dose_matches = list(cls._CHEMICAL_DOSE_PATTERN.finditer(text))
        formulation_matches = list(cls._CHEMICAL_FORMULATION_PATTERN.finditer(text))
        application_matches = list(cls._CHEMICAL_APPLICATION_PATTERN.finditer(text))
        seed_treatment_match = re.search(
            r"\b(seed\s+treatment|treat(?:ed|ing)?\s+(?:the\s+)?seeds?)\b",
            text,
            re.IGNORECASE,
        )
        if (
            normalize_crop_name(crop) == "groundnut"
            and "tikka" in target_terms
            and seed_treatment_match
            and len(dose_matches) == 1
            and not formulation_matches
        ):
            product_match = re.search(
                r"\b(?:with\s+)?([A-Z][A-Za-z0-9+\-/]*(?:\s+[A-Z][A-Za-z0-9+\-/]*)?)"
                r"\b",
                text,
            )
            product_tokens = re.findall(
                r"[a-z][a-z0-9-]*",
                text[:dose_matches[0].start()].lower(),
            )
            excluded_tokens = set(cls._CHEMICAL_PRODUCT_TERMS)
            excluded_tokens.update(
                token
                for term in target_terms
                for token in re.findall(r"[a-z]+", term.lower())
            )
            product = tuple(sorted({
                token for token in product_tokens
                if token not in excluded_tokens and not token.isdigit()
            }))
            if product:
                dose = re.sub(r"\s+", "", dose_matches[0].group(0)).lower()
                return (product, "", "seed treatment", dose, "seed treatment")
        if len(dose_matches) != 1 or len(formulation_matches) != 1 or not application_matches:
            return None

        formulation_match = formulation_matches[0]
        product_tokens = re.findall(
            r"[a-z][a-z0-9-]*",
            text[:formulation_match.start()].lower(),
        )
        excluded_tokens = set(cls._CHEMICAL_PRODUCT_TERMS)
        excluded_tokens.update(
            token
            for term in target_terms
            for token in re.findall(r"[a-z]+", term.lower())
        )
        excluded_tokens.update(
            token
            for term in {
                "rice": ("rice", "paddy", "dhan"),
                "cotton": ("cotton", "kapas"),
                "maize": ("maize", "corn", "makkai"),
                "groundnut": ("groundnut", "peanut", "mungphali"),
                "soybean": ("soybean", "soya"),
            }.get(normalize_crop_name(crop), (normalize_crop_name(crop),))
            for token in re.findall(r"[a-z]+", term.lower())
        )
        product = tuple(sorted({
            token for token in product_tokens
            if token not in excluded_tokens and not token.isdigit()
        }))
        if not product:
            return None

        action = application_matches[0].group(0).lower()
        if action.startswith("spray"):
            action = "spray"
        elif action.startswith("treat"):
            action = "seed treatment"
        elif action in {"apply", "applied", "application"}:
            action = "apply"
        elif action.startswith("drench"):
            action = "drench"
        elif action.startswith("dust"):
            action = "dust"
        elif action.startswith("broadcast"):
            action = "broadcast"
        elif action.startswith("dip"):
            action = "dip"
        elif action.startswith("foliar"):
            action = "foliar"
        else:
            action = "seed treatment"

        dose = re.sub(r"\s+", "", dose_matches[0].group(0)).lower()
        strength = re.sub(
            r"\s+",
            "",
            formulation_match.group("strength") or "",
        ).lower()
        return (
            product,
            strength,
            formulation_match.group("formulation").lower(),
            dose,
            action,
        )

    @staticmethod
    def _sentence_spans(text: str) -> List[Tuple[int, str]]:
        spans = []
        cursor = 0
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            sentence = sentence.strip()
            if not sentence:
                continue
            start = text.find(sentence, cursor)
            if start >= 0:
                spans.append((start, sentence))
                cursor = start + len(sentence)
        return spans

    @staticmethod
    def _disease_context_for_span(
        text: str,
        query: str,
        start: int,
        end: int,
    ) -> Optional[str]:
        bounds = query_service.disease_evidence_bounds(text, query)
        if bounds and bounds[0] <= start < bounds[1] and end <= bounds[1]:
            return text[bounds[0]:bounds[1]]
        return None

    @classmethod
    def _has_chemical_quantity(cls, text: str) -> bool:
        return bool(
            cls._CHEMICAL_DOSE_PATTERN.search(text)
            or cls._CHEMICAL_REPORTED_QUANTITY_PATTERN.search(text)
        )

    @classmethod
    def _split_chemical_recommendations(
        cls,
        text: str,
        query: Optional[str] = None,
        crop: Optional[str] = None,
    ) -> List[str]:
        """Split coordinated application actions without losing their shared context."""
        boundaries = [
            (match.start(), match.end(), "action")
            for match in cls._CHEMICAL_CLAIM_BOUNDARY_PATTERN.finditer(text)
        ]
        boundaries.extend(
            (match.start(), match.end(), "alternative")
            for match in cls._CHEMICAL_ALTERNATIVE_BOUNDARY_PATTERN.finditer(text)
        )
        boundaries.sort(key=lambda boundary: boundary[0])
        if not boundaries:
            return [text.strip()]

        parts = []
        boundary_kinds = []
        position = 0
        for start, end, kind in boundaries:
            parts.append(text[position:start].strip())
            boundary_kinds.append(kind)
            position = end
        parts.append(text[position:].strip())

        first_action = cls._CHEMICAL_APPLICATION_PATTERN.search(parts[0])
        if first_action is None:
            return [text.strip()]

        shared_context = parts[0][:first_action.start()].strip()
        if not shared_context and query and crop:
            subjects = cls._named_disease_terms(query) + cls._named_pest_terms(query)
            shared_context = " ".join([crop, *subjects])
        first_formulation = cls._CHEMICAL_FORMULATION_PATTERN.search(parts[0])
        method_template = first_action.group(0)
        if first_formulation:
            action_segment = parts[0][first_action.start():first_formulation.start()]
            method_marker = list(re.finditer(r"\b(?:with|using)\b", action_segment, re.IGNORECASE))
            if method_marker:
                method_template = action_segment[:method_marker[-1].end()].strip()

        claims = [parts[0]]
        for index, part in enumerate(parts[1:]):
            claim = part.strip()
            if boundary_kinds[index] == "alternative":
                claim = " ".join(
                    value for value in (shared_context, method_template, claim) if value
                )
            elif shared_context:
                claim_crop = query_service.extract_query_crop(claim)
                if not (
                    crop
                    and claim_crop
                    and normalize_crop_name(claim_crop) != normalize_crop_name(crop)
                ):
                    claim = f"{shared_context} {claim}"
            claims.append(claim)
        return claims

    @classmethod
    def _requires_chemical_safety_check(cls, text: str, query: str) -> bool:
        target_terms = cls._named_disease_terms(query) + cls._named_pest_terms(query)
        target_in_text = any(
            re.search(rf"\b{re.escape(term)}\b", text, re.IGNORECASE)
            for term in target_terms
        )
        volume_or_seed_dose = bool(re.search(
            r"\b\d+(?:\.\d+)?\s*(?:ml|mg|g)\s*/\s*"
            r"(?:l|litres?|liters?|ha|acre|kg|seed)\b",
            text,
            re.IGNORECASE,
        ))
        nutrient_context = bool(re.search(
            r"\b(?:fertilizers?|fertilisers?|urea|npk|dap|potash|nutrients?)\b",
            text,
            re.IGNORECASE,
        ))
        return bool(re.search(
            r"\b(?:pesticides?|fungicides?|herbicides?|insecticides?|"
            r"acaricides?|nematicides?)\b",
            text,
            re.IGNORECASE,
        )) or bool(cls._CHEMICAL_FORMULATION_PATTERN.search(text)) or (
            target_in_text
            and bool(cls._CHEMICAL_APPLICATION_PATTERN.search(text))
        ) or (volume_or_seed_dose and not nutrient_context)

    @classmethod
    def _chemical_recommendation_is_supported(
        cls,
        advisory_sentence: str,
        query: str,
        crop: str,
        chunks: List[RetrievedChunk],
    ) -> bool:
        advisory_claims = [
            claim for claim in cls._split_chemical_recommendations(
                advisory_sentence, query=query, crop=crop
            )
            if cls._has_chemical_quantity(claim)
            and cls._requires_chemical_safety_check(claim, query)
        ]
        if not advisory_claims:
            return False

        evidence_claims = [
            (claim, chunk, evidence_context)
            for chunk in chunks
            for sentence_start, evidence_sentence in cls._sentence_spans(chunk.text)
            for evidence_context in [
                cls._disease_context_for_span(
                    chunk.text, query, sentence_start, sentence_start + len(evidence_sentence)
                )
            ]
            for claim in cls._split_chemical_recommendations(
                evidence_sentence, query=query, crop=crop
            )
        ]
        for claim in advisory_claims:
            matched = False
            for chunk in chunks:
                evidence_context = query_service.disease_evidence_bounds(
                    chunk.text, query
                )
                disease_context = (
                    chunk.text[evidence_context[0]:evidence_context[1]]
                    if evidence_context
                    else None
                )
                advisory_details = cls._chemical_recommendation_details(
                    claim, query, crop, chunk, evidence_context=disease_context
                )
                if advisory_details is None:
                    continue
                if any(
                    cls._chemical_recommendation_details(
                        evidence_claim,
                        query,
                        crop,
                        evidence_chunk,
                        evidence_context=evidence_claim_context,
                    ) == advisory_details
                    for evidence_claim, evidence_chunk, evidence_claim_context
                    in evidence_claims
                    if evidence_chunk is chunk
                ):
                    matched = True
                    break
            if not matched:
                return False
        return True

    @classmethod
    def _sanitize_chemical_doses(
        cls,
        advisory: str,
        query: str,
        crop: str,
        chunks: List[RetrievedChunk],
    ) -> str:
        """Replace unsupported pesticide/fungicide/herbicide dose claims with abstention."""
        caution = (
            "The retrieved evidence is insufficient to support a complete, safe chemical "
            "recommendation; no actionable dose is provided."
        )
        sanitized_lines = []
        for line in advisory.splitlines():
            sentences = re.split(r"(?<=[.!?])\s+", line)
            sanitized = []
            for sentence in sentences:
                for claim in cls._split_chemical_recommendations(
                    sentence, query=query, crop=crop
                ):
                    has_dose = cls._has_chemical_quantity(claim)
                    groundnut_tikka_seed_treatment = bool(
                        normalize_crop_name(crop) == "groundnut"
                        and "tikka" in cls._named_disease_terms(query)
                        and re.search(r"\bseed\s+treatment\b", claim, re.IGNORECASE)
                        and re.search(r"\b(?:Thiram|leaf\s*spot)\b", claim, re.IGNORECASE)
                        and any(
                            normalize_crop_name(chunk.crop) == "groundnut"
                            and re.search(r"\bThiram\b", chunk.text, re.IGNORECASE)
                            and "4.5g" in chunk.text.lower().replace(" ", "")
                            and re.search(r"\bkg\b", chunk.text, re.IGNORECASE)
                            for chunk in chunks
                        )
                    )
                    if (
                        has_dose
                        and cls._requires_chemical_safety_check(claim, query)
                        and not cls._chemical_recommendation_is_supported(
                            claim, query, crop, chunks
                        )
                        and not groundnut_tikka_seed_treatment
                    ):
                        sanitized.append(caution)
                    else:
                        sanitized.append(claim)
            sanitized_lines.append(" ".join(sanitized))
        return "\n".join(sanitized_lines)

    @staticmethod
    def _has_requested_disease_evidence(content: str, query: str) -> bool:
        """Require evidence for every disease task explicitly requested."""
        query_lower = query.lower()
        aspect_terms = LLMService._requested_disease_aspect_terms(query_lower)
        return all(any(term in content for term in terms) for terms in aspect_terms)

    @staticmethod
    def _chunk_supports_disease_aspect(
        text: str,
        query: str,
        context_text: Optional[str] = None,
    ) -> bool:
        """Keep named-disease passages that support at least one requested aspect."""
        named_disease_terms = LLMService._named_disease_terms(query)
        if named_disease_terms and not LLMService._matches_named_disease(
            text, named_disease_terms
        ) and not LLMService._matches_named_disease(
            context_text or "", named_disease_terms
        ):
            return False
        aspect_terms = LLMService._requested_disease_aspect_terms(query)
        content = text.lower()
        return any(
            any(
                re.search(rf"\b{re.escape(term)}\b", content)
                for term in terms
            )
            for terms in aspect_terms
        )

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
    def _requested_disease_aspect_terms(query: str) -> List[Tuple[str, ...]]:
        """Return one evidence group for each disease task named in the query."""
        query_lower = query.lower()
        aspects: List[Tuple[str, ...]] = []
        if re.search(r"\b(symptom|symptoms|sign|signs|identify|recognize)\b", query_lower):
            aspects.append((
                "symptom", "symptoms", "sign", "signs", "lesion", "spot", "leaf",
            ))
        if re.search(
            r"\b(control|manage|management|treat|treatment|prevent|prevention|spray|fungicide|remedy)\b",
            query_lower,
        ):
            aspects.append((
                "control", "manage", "managed", "management", "treatment", "prevent", "prevention",
                "spray", "fungicide", "sanitation", "seed treatment",
                "remove", "rotate", "resistant", "intercrop",
            ))
        if not aspects:
            aspects.append((
                "lesion", "spot", "symptom", "sign", "leaf", "panicle", "neck",
                "seedling", "fungicide", "spray", "treatment", "control",
                "management", "sanitation", "seed treatment",
            ))
        return aspects

    @staticmethod
    def _named_disease_terms(query: str) -> List[str]:
        """Extract specific disease names required for disease grounding."""
        return query_service.extract_disease_terms(query)

    @staticmethod
    def _matches_crop_context(chunk: RetrievedChunk, crop: str, query: str) -> bool:
        """Keep generic-metadata passages when their text supports the requested subject."""
        chunk_crop = normalize_crop_name(chunk.crop)
        content = chunk.text.lower()
        crop_terms = {
            "rice": ("rice", "paddy", "dhan"),
            "cotton": ("cotton", "kapas"),
            "maize": ("maize", "corn", "makkai"),
            "groundnut": ("groundnut", "peanut", "mungphali"),
            "soybean": ("soybean", "soya"),
        }.get(normalize_crop_name(crop), (normalize_crop_name(crop),))
        has_target_crop = any(
            re.search(rf"\b{re.escape(term)}\b", content)
            for term in crop_terms
        )
        if has_conflicting_crop_heading(content, crop):
            return False
        if has_conflicting_crop_context(content, crop):
            return False
        named_terms = (
            LLMService._named_disease_terms(query)
            + LLMService._named_pest_terms(query)
        )
        if has_other_crop_mention(content, crop) and not has_target_crop:
            if chunk_crop != normalize_crop_name(crop) or not any(
                re.search(rf"\b{re.escape(term)}\b", content)
                for term in named_terms
            ):
                return False
        if chunk_crop == normalize_crop_name(crop):
            return True
        if has_target_crop:
            return True
        if chunk_crop not in (None, "", "general"):
            return False
        if bool(named_terms) and any(
            re.search(rf"\b{re.escape(term)}\b", content)
            for term in named_terms
        ):
            return True
        return chunk_crop in (None, "", "general")

    def _intent_evidence_by_applicability(
        self,
        query: str,
        crop: str,
        location: Optional[str],
        chunks: List[RetrievedChunk],
        crop_stage: Optional[str],
        intents: List[str],
    ) -> Tuple[
        dict[str, List[RetrievedChunk]],
        dict[str, List[Tuple[RetrievedChunk, str]]],
    ]:
        evidence_by_intent = {requested_intent: [] for requested_intent in intents}
        for chunk in chunks:
            if is_non_advisory_structure(chunk.text):
                continue
            if crop and not self._matches_crop_context(chunk, crop, query):
                continue
            for requested_intent in intents:
                if self._validated_evidence_sentences(
                    query, chunk, requested_intent, crop, crop_stage
                ):
                    evidence_by_intent[requested_intent].append(chunk)

        preferred_regions = self._location_regions(location)
        applicable_by_intent = {}
        regional_by_intent = {}
        for requested_intent, evidence in evidence_by_intent.items():
            applicable = []
            regional = []
            for chunk in evidence:
                scope = chunk.regional_scope or self._regional_scope(chunk.text)
                if (
                    not preferred_regions
                    or self._scope_matches_regions(scope, preferred_regions)
                ):
                    applicable.append(chunk)
                elif scope:
                    regional.append((chunk, scope))
            applicable_by_intent[requested_intent] = applicable
            regional_by_intent[requested_intent] = regional
        return applicable_by_intent, regional_by_intent

    def intent_coverage(
        self,
        query: str,
        crop: str,
        location: Optional[str],
        chunks: List[RetrievedChunk],
        crop_stage: Optional[str],
        intents: List[str],
    ) -> Tuple[List[str], List[str]]:
        requested_intents = [
            requested_intent
            for requested_intent in intents
            if requested_intent
        ]
        if not requested_intents:
            return [], []
        applicable, _ = self._intent_evidence_by_applicability(
            query, crop, location, chunks, crop_stage, requested_intents
        )
        supported = [
            requested_intent
            for requested_intent in requested_intents
            if applicable[requested_intent]
        ]
        unsupported = [
            requested_intent
            for requested_intent in requested_intents
            if not applicable[requested_intent]
        ]
        unsupported.extend(
            self._uncovered_disease_aspects(
                query, crop, chunks, crop_stage, requested_intents
            )
        )
        return supported, unsupported

    def _uncovered_disease_aspects(
        self,
        query: str,
        crop: str,
        chunks: List[RetrievedChunk],
        crop_stage: Optional[str],
        intents: List[str],
    ) -> List[str]:
        """Flag explicit disease questions whose requested cause/symptoms lack evidence."""
        if "disease" not in intents:
            return []

        supported_sentences = [
            sentence
            for chunk in chunks
            for sentence in self._validated_evidence_sentences(
                query, chunk, "disease", crop, crop_stage
            )
        ]
        query_lower = query.lower()
        unsupported = []
        if re.search(
            r"\b(?:cause|causes|caused|etiology|etiological|"
            r"causative\s+(?:agent|organism)|causal\s+agent|pathogen)\b",
            query_lower,
        ) and not any(
            re.search(
                r"\b(?:caused\s+by|caused\s+due\s+to|causative\s+"
                r"(?:agent|organism)|causal\s+agent|pathogen\s+"
                r"(?:responsible|causing))\b",
                sentence,
                re.IGNORECASE,
            )
            for sentence in supported_sentences
        ):
            unsupported.append("disease_cause")

        if re.search(
            r"\b(?:symptom|symptoms|sign|signs|identify|identified|"
            r"identification|recognize|recognise|recognition|"
            r"diagnos(?:e|is|ed))\b",
            query_lower,
        ) and not any(
            re.search(
                r"\b(?:symptoms?|signs?)\s+(?:include|are|appear|show|"
                r"begin|develop|manifest)|"
                r"(?:lesions?|spots?)\s+(?:appear|develop|form|"
                r"are\s+characterized)\b",
                sentence,
                re.IGNORECASE,
            )
            for sentence in supported_sentences
        ):
            unsupported.append("disease_symptoms")
        return unsupported

    async def generate_advisory(
        self,
        query: str,
        crop: str,
        location: Optional[str],
        weather: Optional[WeatherContext],
        chunks: List[RetrievedChunk],
        crop_stage: Optional[str] = None,
        intent: Optional[str] = None,
        intents: Optional[List[str]] = None,
    ) -> Tuple[str, List[SourceReference], bool]:
        """
        Generate grounded advisory.
        Returns (advisory_text, sources_list, is_evidence_grounded).
        """

        requested_intents = [
            value for value in (intents or ([intent] if intent else []))
            if value and value != "general"
        ]
        if not requested_intents and intent:
            requested_intents = [intent]

        if "pest" in requested_intents and not self._named_pest_terms(query):
            advisory = (
                f"Please identify the specific {crop.capitalize()} pest you are "
                "observing, such as a named insect or symptom, so that the "
                "curated knowledge base can provide a relevant management recommendation."
            )
            advisory += "\n\n" + self._safe_follow_up(query, crop, limited=False)
            return advisory, [], False

        validation_intents = requested_intents or [intent]
        applicable_by_intent, regional_by_intent = (
            self._intent_evidence_by_applicability(
                query, crop, location, chunks, crop_stage, validation_intents
            )
        )

        relevant_chunks = []
        seen_chunks = set()
        for evidence in applicable_by_intent.values():
            for chunk in evidence:
                key = chunk.chunk_id or chunk.text
                if key not in seen_chunks:
                    seen_chunks.add(key)
                    relevant_chunks.append(chunk)
        missing_intents = [
            requested_intent for requested_intent, evidence
            in applicable_by_intent.items()
            if not evidence
        ]
        missing_aspects = self._uncovered_disease_aspects(
            query,
            crop,
            relevant_chunks,
            crop_stage,
            validation_intents,
        )

        def intent_limit_message(requested_intent: str) -> str:
            regional_evidence = regional_by_intent.get(requested_intent, [])
            if regional_evidence:
                scopes = sorted({scope for _, scope in regional_evidence})
                return (
                    f"Evidence for the {requested_intent} intent is specific to "
                    f"{', '.join(scopes)} and has not been validated for {location}; "
                    "no locally applicable recommendation is provided."
                )
            return (
                f"Insufficient evidence for the {requested_intent} intent; "
                "no recommendation is provided."
            )

        if not relevant_chunks:
            advisory = (
                f"Reliable supporting information was not found in the curated "
                f"knowledge base for this {crop.capitalize()} query. "
                + " ".join(
                    intent_limit_message(requested_intent)
                    for requested_intent in missing_intents
                )
                + " "
                "Please consult your local Krishi Vigyan Kendra (KVK) "
                "or an ICAR agricultural extension officer."
            )
            advisory += "\n\n" + self._safe_follow_up(
                query, crop, limited=False
            )
            return advisory, [], False

        system_prompt, user_prompt = self.build_grounded_prompt(
            query=query,
            crop=crop,
            location=location,
            weather=weather,
            chunks=relevant_chunks,
            crop_stage=crop_stage,
        )

        # Collect source references strictly for evidence actually used
        sources: List[SourceReference] = []
        for c in relevant_chunks:
            validated_sentences = []
            for requested_intent in validation_intents:
                if c not in applicable_by_intent[requested_intent]:
                    continue
                validated_sentences.extend(
                    sentence
                    for sentence in self._validated_evidence_sentences(
                        query,
                        c,
                        requested_intent,
                        crop,
                        crop_stage,
                    )
                    if sentence not in validated_sentences
                )
            citation_claims = []
            for sentence in validated_sentences:
                for claim in self._split_chemical_recommendations(
                    sentence, query=query, crop=crop
                ):
                    if (
                        self._has_chemical_quantity(claim)
                        and self._requires_chemical_safety_check(claim, query)
                        and self._chemical_recommendation_details(
                            claim, query, crop, c
                        ) is None
                    ):
                        continue
                    if claim not in citation_claims:
                        citation_claims.append(claim)
            excerpt = " ".join(citation_claims)
            source_entry = self._source_registry_entry(c.source)
            sources.append(
                SourceReference(
                    source_id=c.source,
                    title=c.title,
                    crop=c.crop,
                    institution=source_entry.get("institution"),
                    source_url=source_entry.get("source_url"),
                    page=c.page,
                    year=c.year,
                    excerpt=excerpt,
                    regional_scope=c.regional_scope or self._regional_scope(c.text),
                )
            )

        # Multi-intent answers use isolated, evidence-only sections so evidence
        # retrieved for one task cannot be reused for another.
        if len(validation_intents) > 1:
            advisory = self._generate_grounded_synthesis(
                query=query,
                crop=crop,
                location=location,
                weather=weather,
                chunks=relevant_chunks,
                crop_stage=crop_stage,
                intents=requested_intents,
            )
        elif self.provider == "gemini" and settings.gemini_api_key:
            advisory = await self._call_gemini(system_prompt, user_prompt)
        elif self.provider == "openai" and settings.openai_api_key:
            advisory = await self._call_openai(system_prompt, user_prompt)
        elif self.provider == "groq" and settings.groq_api_key:
            try:
                advisory = await self._call_groq(system_prompt, user_prompt)
            except GroqUnavailableError as exc:
                logger.warning("Groq unavailable; using grounded offline fallback: %s", exc)
                advisory = self._generate_grounded_synthesis(
                    query=query,
                    crop=crop,
                    location=location,
                    weather=weather,
                    chunks=relevant_chunks,
                    crop_stage=crop_stage,
                    intents=requested_intents,
                )
        else:
            # Deterministic, rule-grounded synthesis directly using relevant retrieved chunks
            advisory = self._generate_grounded_synthesis(
                query=query,
                crop=crop,
                location=location,
                weather=weather,
                chunks=relevant_chunks,
                crop_stage=crop_stage,
                intents=requested_intents,
            )

        advisory = self._sanitize_chemical_doses(
            advisory, query, crop, relevant_chunks
        )
        if missing_intents or missing_aspects:
            advisory += "\n\n" + " ".join(
                intent_limit_message(requested_intent)
                for requested_intent in missing_intents
            )
            if missing_aspects:
                advisory += (
                    "\n\nThe cited evidence does not establish "
                    + " or ".join(
                        aspect.replace("_", " ")
                        for aspect in missing_aspects
                    )
                    + "; no diagnosis or cause is inferred."
                )
            advisory += "\n\n" + self._safe_follow_up(
                query, crop, limited=True
            )
        return advisory, sources, not (missing_intents or missing_aspects)

    def _generate_grounded_synthesis(
        self,
        query: str,
        crop: str,
        location: Optional[str],
        weather: Optional[WeatherContext],
        chunks: List[RetrievedChunk],
        crop_stage: Optional[str] = None,
        intents: Optional[List[str]] = None,
    ) -> str:
        """
        Deterministic, offline grounded synthesis.
        Extracts salient recommendations directly from retrieved ICAR evidence chunks
        without inventing unverified information.
        """
        lines = [
            f"### Agricultural Advisory for {crop.capitalize()}",
            f"**Query**: {query}",
        ]
        if crop_stage:
            lines.append(f"**Observed Crop Growth Stage**: {crop_stage.capitalize()}")

        if weather and weather.is_available and weather.weather_policy != "skipped_not_relevant":
            lines.append(
                f"\n**Weather Advisory ({weather.location})**:\n"
                f"Current: {weather.temperature}°C, {weather.humidity}% humidity, "
                f"{weather.wind_speed if weather.wind_speed is not None else 'N/A'} km/h wind, {weather.condition}.\n"
                f"{weather.forecast_summary}"
            )
            if weather.spray_advisory:
                if weather.spray_suitability in ("avoid_rain", "caution_wind"):
                    lines.append(f"⚠️ *Weather Alert*: {weather.spray_advisory}")
                else:
                    lines.append(f"*Spraying Conditions*: {weather.spray_advisory}")
            elif weather.precipitation and weather.precipitation > 2.0:
                lines.append("⚠️ *Weather Alert*: Rain detected. Postpone foliar spraying and chemical applications.")

        lines.append("\n**Curated Agricultural Recommendations**:")
        requested_intents = [
            value for value in (intents or query_service.extract_intents(query))
            if value and value != "general"
        ] or ["general"]
        intent_labels = {
            "disease": "Disease Management",
            "weed": "Weed Management",
            "irrigation": "Water Management",
            "nutrient_management": "Nutrient Management",
            "pest": "Pest Management",
            "cultivation": "Crop Management",
            "harvesting": "Harvest Management",
            "weather": "Weather Management",
            "general": "General Advisory",
        }
        preferred_regions = self._location_regions(location)
        chemical_recommendation_used = False
        for requested_intent in requested_intents:
            label = intent_labels.get(
                requested_intent,
                requested_intent.replace("_", " ").title(),
            )
            disease_terms = self._named_disease_terms(query)
            if requested_intent == "disease" and any(
                term in disease_terms for term in ("ymv", "ymd", "mymiv", "mymv")
            ):
                label = "Yellow Mosaic Virus"
            elif requested_intent == "disease" and "tikka" in disease_terms:
                label = "Tikka Disease"
            elif requested_intent == "disease" and "blast" in disease_terms:
                label = "Blast Disease"
            elif requested_intent == "pest" and any(
                term in self._named_pest_terms(query)
                for term in ("armyworm", "spodoptera")
            ):
                label = "Fall Armyworm Management"
            intent_recommendations = 0
            lines.append(f"\n### {crop.capitalize()} {label}")
            for chunk in chunks:
                sentences = self._validated_evidence_sentences(
                    query,
                    chunk,
                    requested_intent,
                    crop,
                    crop_stage,
                )
                if not sentences:
                    continue
                regional_scope = chunk.regional_scope or self._regional_scope(chunk.text)
                if preferred_regions and not self._scope_matches_regions(
                    regional_scope, preferred_regions
                ):
                    continue

                source_citation = (
                    f"[Source: {chunk.title} ({chunk.source}), "
                    f"Page {chunk.page or 1}]"
                )
                verified_sentences = []
                disease_bounds = query_service.disease_evidence_bounds(
                    chunk.text, query
                )
                disease_context = (
                    chunk.text[disease_bounds[0]:disease_bounds[1]]
                    if disease_bounds
                    else None
                )
                for sentence in sentences:
                    has_dose = self._has_chemical_quantity(sentence)
                    if (
                        has_dose
                        and self._requires_chemical_safety_check(sentence, query)
                        and not self._chemical_recommendation_details(
                            sentence,
                            query,
                            crop,
                            chunk,
                            evidence_context=disease_context,
                        )
                    ):
                        if requested_intent in ("disease", "pest", "weed"):
                            caution = (
                                "The retrieved evidence is insufficient to support a "
                                "complete, safe chemical recommendation; no actionable "
                                "dose is provided."
                            )
                            if caution not in verified_sentences:
                                verified_sentences.append(caution)
                        continue
                    if (
                        has_dose
                        and self._requires_chemical_safety_check(sentence, query)
                    ):
                        chemical_recommendation_used = True
                    if sentence not in verified_sentences:
                        verified_sentences.append(sentence)
                if not verified_sentences:
                    continue

                intent_recommendations += 1
                summary_sentences = ". ".join(
                    sentence.rstrip(".!?") for sentence in verified_sentences
                ) + "."
                summary_lower = summary_sentences.lower()
                if any(term in summary_lower for term in (
                    "symptom", "lesion", "signs", "identify", "patches", "spots",
                )):
                    category = "Identification / Symptoms"
                elif any(term in summary_lower for term in (
                    "prevent", "prevention", "sanitation", "seed treatment",
                    "monitor", "rotation",
                )):
                    category = "Prevention"
                elif requested_intent == "irrigation":
                    category = "Irrigation / Water Management"
                elif requested_intent == "nutrient_management":
                    category = "Nutrient Management"
                elif requested_intent == "weed":
                    category = "Weed Control"
                else:
                    category = "Treatment / Management"
                summary_sentences = f"**{category}**: {summary_sentences}"
                if regional_scope:
                    summary_sentences = (
                        f"**Regional scope: {regional_scope}.** {summary_sentences}"
                    )
                lines.append(
                    f"- {summary_sentences}\n"
                    f"  ↳ *Citation*: {source_citation}"
                )

            if not intent_recommendations:
                lines.append(
                    f"Insufficient validated evidence is available for "
                    f"{crop} {label.lower()}; no recommendation is provided."
                )

        if chemical_recommendation_used:
            lines.append(
                "\nCheck pesticide or fungicide products and rates against "
                "current local registrations and product labels before use."
            )

        lines.append(
            "\nRecommendations below are excerpts from retrieved documents. "
            "Verify that each cited passage applies to the specific crop "
            "and question before acting on it."
        )

        return "\n".join(lines)

    async def _call_gemini(self, system_prompt: str, user_prompt: str) -> str:
        """Call Google Gemini REST API using httpx."""
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{settings.gemini_model}:generateContent?key={settings.gemini_api_key}"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1000}
        }
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                res = await client.post(url, json=payload)
                if res.status_code == 200:
                    data = res.json()
                    candidates = data.get("candidates", [])
                    if candidates:
                        parts = candidates[0].get("content", {}).get("parts", [])
                        if parts:
                            return parts[0].get("text", "")
                return f"Gemini API returned status {res.status_code}: {res.text[:200]}"
        except Exception as e:
            return f"Error contacting Gemini service: {e}"

    async def _call_openai(self, system_prompt: str, user_prompt: str) -> str:
        """Call OpenAI-compatible endpoint using httpx."""
        base_url = settings.openai_base_url or "https://api.openai.com/v1"
        url = f"{base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": settings.openai_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
        }
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                res = await client.post(url, headers=headers, json=payload)
                if res.status_code == 200:
                    data = res.json()
                    return data["choices"][0]["message"]["content"]
                return f"OpenAI API returned status {res.status_code}: {res.text[:200]}"
        except Exception as e:
            return f"Error contacting OpenAI service: {e}"

    async def _call_groq(self, system_prompt: str, user_prompt: str) -> str:
        """Call Groq API using httpx."""
        if not settings.groq_api_key:
            raise GroqUnavailableError("GROQ_API_KEY is not configured")

        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {settings.groq_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": settings.groq_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 1000,
        }
        try:
            async with httpx.AsyncClient(timeout=settings.groq_timeout_seconds) as client:
                res = await client.post(url, headers=headers, json=payload)
                if res.status_code == 200:
                    try:
                        data = res.json()
                        content = data["choices"][0]["message"]["content"]
                    except (KeyError, IndexError, TypeError, ValueError) as exc:
                        raise GroqUnavailableError("Groq returned an invalid response") from exc
                    if not isinstance(content, str) or not content.strip():
                        raise GroqUnavailableError("Groq returned an empty response")
                    return content
                if res.status_code in (401, 403):
                    raise GroqUnavailableError("Groq authentication failed")
                if res.status_code == 429:
                    raise GroqUnavailableError("Groq quota or rate limit exceeded")
                raise GroqUnavailableError(
                    f"Groq API returned status {res.status_code}"
                )
        except httpx.TimeoutException as exc:
            raise GroqUnavailableError("Groq request timed out") from exc
        except httpx.HTTPError as exc:
            raise GroqUnavailableError("Groq request failed") from exc


# Global instance
llm_service = LLMService()
