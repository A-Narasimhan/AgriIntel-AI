from pathlib import Path
import re

path = Path("app/services/llm_service.py")
source = path.read_text(encoding="utf-8")

start = source.find("    @staticmethod\n    def _has_relevant_evidence(")
if start == -1:
    start = source.find("    @staticmethod\r\n    def _has_relevant_evidence(")

end = source.find("    async def generate_advisory(", start)
if start == -1 or end == -1:
    raise SystemExit(
        "Could not safely locate the method boundaries. No changes made."
    )

replacement = '''    @staticmethod
    def _has_relevant_evidence(
        query: str,
        chunks: List[RetrievedChunk],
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
                ),
            ],
            "pest": [
                (
                    "pest", "insect", "bollworm", "whitefly",
                    "aphid", "thrips",
                ),
                (
                    "control", "management", "monitoring",
                    "infestation", "treatment",
                ),
            ],
            "disease": [
                (
                    "disease", "rot", "blight", "rust", "wilt",
                    "mildew", "tikka",
                ),
                (
                    "control", "management", "symptom",
                    "treatment", "prevention",
                ),
            ],
            "nutrient": [
                (
                    "fertilizer", "fertiliser", "nutrient",
                    "urea", "npk", "dap",
                ),
                (
                    "application", "deficiency", "dose",
                    "recommendation", "management",
                ),
            ],
        }

        # Detect the question's intent using its wording.
        if any(term in query_lower for term in (
            "irrigation", "irrigate", "watering", "water requirement",
            "drought", "water stress", "moisture stress",
        )):
            detected_intent = "irrigation"
        elif any(term in query_lower for term in (
            "pest", "insect", "bollworm", "whitefly", "aphid", "thrips",
        )):
            detected_intent = "pest"
        elif any(term in query_lower for term in (
            "disease", "rot", "blight", "rust", "wilt", "mildew", "tikka",
        )):
            detected_intent = "disease"
        elif any(term in query_lower for term in (
            "fertilizer", "fertiliser", "nutrient", "urea", "npk",
            "dap", "deficiency",
        )):
            detected_intent = "nutrient"
        else:
            # Do not claim evidence is relevant when the intent is unknown.
            return False

        groups = intent_groups[detected_intent]

        for chunk in chunks:
            content = f"{chunk.topic or ''} {chunk.text}".lower()

            # For irrigation questions, require BOTH water-management
            # evidence and a relevant stage/stress signal in the same chunk.
            if detected_intent == "irrigation":
                water_terms = (
                    "irrigation schedule",
                    "irrigation at",
                    "irrigate at",
                    "irrigation during",
                    "water should be applied",
                    "apply irrigation",
                    "irrigations should",
                    "water requirement",
                    "water stress management",
                    "irrigation",
                    "irrigate",
                )
                stage_terms = (
                    "flowering",
                    "boll formation",
                    "boll development",
                    "boll filling",
                    "critical stage",
                    "critical stages",
                    "water stress",
                    "moisture stress",
                )

                if (
                    any(term in content for term in water_terms)
                    and any(term in content for term in stage_terms)
                ):
                    return True

                continue

            if all(
                any(term in content for term in group)
                for group in groups
            ):
                return True

        return False


'''

backup = path.with_suffix(".py.bak")
backup.write_text(source, encoding="utf-8")
path.write_text(source[:start] + replacement + source[end:], encoding="utf-8")

print(f"Backup saved to: {backup}")
print(f"Updated: {path}")
