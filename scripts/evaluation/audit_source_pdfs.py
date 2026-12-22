"""Offline source audit for all local crop PDFs."""

import json
import re
import sys
from pathlib import Path

import pymupdf


ROOT = Path(__file__).resolve().parents[2]
PDF_ROOT = ROOT / "data" / "knowledge_base"
OUT_DIR = ROOT / "evaluation" / "five_crop_source_audit"

CATEGORY_TERMS = {
    "disease": ("disease", "leaf spot", "blast", "rust", "blight", "wilt", "mosaic", "tikka"),
    "pest": ("pest", "aphid", "bollworm", "armyworm", "planthopper", "thrips", "caterpillar"),
    "irrigation": ("irrigation", "watering", "dry spell", "moisture", "water management"),
    "fertilizer": ("fertilizer", "nutrient", "urea", "npk", "dap", "nitrogen", "potash"),
    "weed": ("weed", "weeding", "herbicide", "weedicide"),
    "cultivation": ("sowing", "planting", "spacing", "variety", "seed rate", "nursery"),
    "harvesting": ("harvest", "maturity", "picking", "threshing", "storage"),
    "weather": ("rainfall", "rain", "humidity", "temperature", "weather", "drain"),
}


def normalized(text):
    return " ".join((text or "").split())


def sentence_matches(text, terms):
    haystack = text.lower()
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    matches = []
    for sentence in sentences:
        sentence = normalized(sentence)
        if len(sentence) < 25:
            continue
        if any(re.search(rf"\b{re.escape(term)}\b", sentence.lower()) for term in terms):
            matches.append(sentence)
    return matches


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    audit = {
        "run_type": "complete_offline_original_pdf_source_audit",
        "documents": [],
        "handoffs": [],
    }
    mixed_crop_terms = (
        "rice", "paddy", "cotton", "maize", "corn", "groundnut", "peanut",
        "soybean", "sorghum", "sugarcane", "ridge gourd", "sesame", "niger",
    )

    for crop_dir in sorted(PDF_ROOT.iterdir()):
        if not crop_dir.is_dir():
            continue
        crop = crop_dir.name
        for pdf_path in sorted(crop_dir.glob("*.pdf")):
            try:
                document = pymupdf.open(pdf_path)
            except Exception as exc:
                audit["documents"].append({
                    "crop_metadata": crop,
                    "document": pdf_path.name,
                    "status": "unreadable",
                    "error": str(exc),
                })
                continue
            pages = []
            for page_index in range(document.page_count):
                text = normalized(document[page_index].get_text("text"))
                if not text:
                    continue
                category_matches = {}
                for category, terms in CATEGORY_TERMS.items():
                    matches = sentence_matches(text, terms)
                    if matches:
                        category_matches[category] = matches[:8]
                if category_matches:
                    lower = text.lower()
                    mentioned_crops = [
                        name for name in mixed_crop_terms
                        if re.search(rf"\b{re.escape(name)}\b", lower)
                    ]
                    pages.append({
                        "page": page_index + 1,
                        "mentioned_crop_terms": mentioned_crops,
                        "category_matches": category_matches,
                        "text_preview": text[:1200],
                    })
            audit["documents"].append({
                "crop_metadata": crop,
                "document": pdf_path.name,
                "status": "read",
                "page_count": document.page_count,
                "pages_with_actionable_terms": len(pages),
                "pages": pages,
            })

    (OUT_DIR / "source_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    cotton = [
        document for document in audit["documents"]
        if document["crop_metadata"] == "cotton"
    ]
    cotton_aphid = []
    for document in cotton:
        for page in document.get("pages", []):
            aphid_matches = [
                sentence for sentence in (
                    page["category_matches"].get("pest", [])
                )
                if re.search(r"\baphid(?:s)?\b", sentence, re.IGNORECASE)
            ]
            if aphid_matches:
                cotton_aphid.append({
                    "document": document["document"],
                    "page": page["page"],
                    "passages": aphid_matches,
                    "application_method_explicit": any(
                        re.search(r"\b(spray|spraying|seed treatment|drench|apply|application)\b", p, re.IGNORECASE)
                        for p in aphid_matches
                    ),
                })
    (OUT_DIR / "cotton_aphid_audit.json").write_text(
        json.dumps(cotton_aphid, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps({
        "documents": len(audit["documents"]),
        "cotton_aphid_hits": cotton_aphid,
    }, indent=2, ensure_ascii=False)[:12000])


if __name__ == "__main__":
    main()
