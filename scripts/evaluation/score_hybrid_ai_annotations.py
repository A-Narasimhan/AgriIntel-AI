"""Create a transparent, deterministic AI-assisted relevance pass for hybrid RRF.

This is a lexical/rule-based screening method, not an LLM call or a substitute
for expert review. It writes a new CSV and leaves all source artifacts intact.
"""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EVALUATION = ROOT / "data" / "evaluation"
SOURCE = EVALUATION / "agriintel_current_hybrid_unjudged_annotation.csv"
POOL = EVALUATION / "agriintel_annotation_sheet.csv"
RESULTS = EVALUATION / "agriintel_query_results.csv"
OUTPUT = EVALUATION / "agriintel_current_hybrid_ai_judgments.csv"
METRICS = EVALUATION / "agriintel_current_hybrid_ai_metrics.json"

STOP = set(
    "a an and are as at be before by can does during for from has how in is it "
    "its of on or should the these this to under what when which why with "
    "would suitable recommended recommend manage managed management use used "
    "reduce help prevent identify indicate show signs practice practices "
    "crop crops farming agricultural".split()
)
CROP_ALIASES = {
    "rice": {"rice", "paddy"},
    "cotton": {"cotton"},
    "maize": {"maize", "corn"},
    "groundnut": {"groundnut", "peanut"},
    "soybean": {"soybean", "soya", "soy"},
}
ALIASES = {
    "pink bollworm": ("pink bollworm", "pbw"),
    "leaf curl virus": ("leaf curl virus", "cotton leaf curl", "clcv"),
    "tikka leaf spot": ("tikka", "early leaf spot", "late leaf spot"),
    "fall armyworm": ("fall armyworm", "spodoptera frugiperda"),
    "turcicum leaf blight": ("turcicum", "northern corn leaf blight"),
    "brown spot": ("brown spot", "helminthosporium"),
    "bacterial blight": ("bacterial blight", "blight"),
    "collar rot": ("collar rot", "sclerotium"),
    "waterlogging": ("waterlogging", "water logging", "excess water"),
    "water stress": ("water stress", "moisture stress", "drought"),
    "broad bed furrow": ("broad bed furrow", "bbf"),
    "gypsum": ("gypsum", "calcium sulphate", "calcium sulfate"),
    "inoculation": ("inoculation", "rhizobium", "biofertilizer"),
    "whitefly": ("whitefly", "white fly", "bemisia"),
    "semilooper": ("semilooper", "semi-looper"),
    "lodging": ("lodging", "lodged"),
    "harvest": ("harvest", "harvesting", "maturity", "mature"),
    "weed": ("weed", "weeds", "herbicide"),
    "irrigation": ("irrigation", "irrigate", "water application"),
    "fertilizer": ("fertilizer", "fertiliser", "nutrient", "npk", "nitrogen"),
}
INTENT_TERMS = {
    "disease": {"disease", "symptom", "lesion", "blight", "spot", "rot", "rust", "virus"},
    "pest": {"pest", "worm", "bollworm", "armyworm", "whitefly", "caterpillar", "insect"},
    "irrigation": {"irrigation", "water", "moisture", "drought", "waterlogging"},
    "nutrient_management": {"fertilizer", "fertiliser", "nutrient", "nitrogen", "phosphorus", "potash", "npk", "gypsum", "calcium", "zinc", "deficiency"},
    "cultivation": {"spacing", "seed", "sowing", "planting", "transplanting", "nursery", "rate", "cultivation"},
    "seed_selection": {"seed", "variety", "treatment", "treated", "sowing", "planting"},
    "weed": {"weed", "herbicide", "pre-emergence", "emergence", "weeding"},
    "harvesting": {"harvest", "harvesting", "maturity", "mature", "picking", "drying"},
    "crop_growth": {"growth", "stage", "boll", "square", "lodging", "flowering", "grain", "stress", "shedding"},
}
GENERIC_ANCHORS = STOP | {
    "cotton", "rice", "paddy", "maize", "corn", "groundnut", "peanut",
    "soybean", "soya", "soy", "economic", "management", "control", "controlled",
    "treatment", "treated", "recommended", "recommendation", "practice",
    "practices", "stage", "stages", "crop", "seed", "seeds",
}


def normalize(text):
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def stem(token):
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def contains_concept(text, concept):
    normalized = f" {normalize(text)} "
    forms = ALIASES.get(concept, (concept,))
    return any(f" {normalize(form)} " in normalized for form in forms)


def query_anchors(query, crop):
    tokens = [stem(t) for t in normalize(query).split()]
    crop_words = set()
    for values in CROP_ALIASES.values():
        crop_words.update(values)
    anchors = []
    for token in tokens:
        if token not in GENERIC_ANCHORS and token not in crop_words and len(token) > 2 and token not in anchors:
            anchors.append(token)
    # Keep query-specific crop/disease expressions as matched concepts.
    concepts = [key for key in ALIASES if contains_concept(query, key)]
    concept_words = {
        word for concept in concepts for word in normalize(concept).split()
    }
    anchors = [word for word in anchors if word not in concept_words]
    return anchors, concepts


def score_pair(row):
    query = row["query"]
    passage = row["passage_text"]
    crop = row["crop"].lower()
    qn, pn = normalize(query), normalize(passage)
    passage_tokens = {stem(t) for t in pn.split()}
    anchors, concepts = query_anchors(query, crop)
    matched = [term for term in anchors if term in passage_tokens]
    concepts_found = [term for term in concepts if contains_concept(passage, term)]
    denom = max(len(anchors), 1)
    coverage = (len(matched) + len(concepts_found)) / max(denom + len(concepts), 1)

    source = normalize(row.get("source", ""))
    crop_terms = CROP_ALIASES.get(crop, {crop})
    source_match = any(normalize(alias) in source for alias in crop_terms)
    explicit_crop = any(f" {normalize(alias)} " in f" {pn} " for alias in crop_terms)
    foreign_crops = {
        name for name, aliases in CROP_ALIASES.items() if name != crop
        for alias in aliases if f" {normalize(alias)} " in f" {pn} "
    }
    crop_match = explicit_crop or source_match
    crop_conflict = bool(foreign_crops) and not explicit_crop and not source_match

    intent = row.get("intent", "").lower()
    intent_signal = any(
        term in pn for term in INTENT_TERMS.get(intent, set())
    )
    direct_terms = {
        "threshold": ("threshold", "economic threshold", "etl"),
        "symptom": ("symptom", "lesion", "spots", "damage", "yellowing"),
        "spread": ("spread", "vector", "transmit", "transmission"),
        "critical": ("critical stage", "sensitive stage", "flowering", "pod development", "boll development"),
        "spacing": ("spacing", "row spacing", "plant spacing"),
        "deficiency": ("deficiency", "deficient", "symptoms", "chlorosis"),
        "maturity": ("maturity", "mature", "harvest", "picking"),
    }
    requested_direct = [
        key for key, forms in direct_terms.items()
        if any(normalize(form) in qn for form in forms)
    ]
    direct_found = [
        key for key in requested_direct
        if any(normalize(form) in pn for form in direct_terms[key])
    ]
    direct_missing = [key for key in requested_direct if key not in direct_found]

    if crop_conflict:
        label = 0
    elif crop_match and coverage >= 0.65 and intent_signal and not direct_missing:
        label = 2
    elif crop_match and (coverage >= 0.20 or (intent_signal and concepts_found)):
        label = 1
    else:
        label = 0

    evidence = []
    if explicit_crop:
        evidence.append(f"passage names {crop}")
    elif source_match:
        evidence.append(f"source is {crop}-specific")
    if concepts_found:
        evidence.append("topic match: " + ", ".join(concepts_found[:2]))
    elif matched:
        evidence.append("query terms: " + ", ".join(matched[:3]))
    if intent_signal:
        evidence.append(f"supports {intent.replace('_', ' ')}")
    if direct_missing:
        evidence.append("does not establish requested " + ", ".join(direct_missing[:2]))
    if crop_conflict:
        evidence.append("crop mismatch")
    if not evidence:
        evidence.append("no clear crop/topic support in passage")
    reason = "; ".join(evidence)
    return label, reason, {
        "anchor_coverage": round(coverage, 3),
        "crop_match": crop_match,
        "intent_signal": intent_signal,
        "matched_terms": matched,
        "matched_concepts": concepts_found,
    }


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def main():
    fields, pending = read_csv(SOURCE)
    _, pool = read_csv(POOL)
    _, query_results = read_csv(RESULTS)
    for row in pending:
        label, reason, details = score_pair(row)
        row["ai_suggested_relevance_label"] = str(label)
        row["ai_reasoning"] = reason
        row["judgment_provenance"] = "AI-generated; deterministic lexical/rule-based; not human-verified"

    # Carry the three already-finalized D-result judgments into the new file
    # unchanged; AI labels are only assigned to the 201 pending rows.
    d_results = {
        r["query_id"]: r for r in query_results
        if r["configuration"] == "D_current_hybrid_RRF"
    }
    human_output_rows = []
    seen_human = set()
    for row in pool:
        if "D_current_hybrid_RRF" not in row.get("retrieved_by_configurations", ""):
            continue
        value = row.get("final_relevance_label", "").strip()
        if value not in {"0", "1", "2"}:
            continue
        result = d_results.get(row["query_id"], {})
        try:
            ranks = json.loads(result.get("retrieved_chunk_ids", "[]"))
            rank = ranks.index(row.get("chunk_id", "")) + 1
        except (ValueError, json.JSONDecodeError):
            continue
        key = (row["query_id"], row.get("chunk_id", ""))
        if key in seen_human:
            continue
        seen_human.add(key)
        human_output_rows.append({
            "query_id": row["query_id"],
            "query": row["query"],
            "crop": row["crop"],
            "intent": row["intent"],
            "passage_text": row["passage_text"],
            "source": row.get("source_document", ""),
            "page": row.get("page", ""),
            "rank": str(rank),
            "final_relevance_label": value,
            "ai_suggested_relevance_label": "",
            "ai_reasoning": "",
            "judgment_provenance": "Existing human-final label preserved; not AI-generated or overridden",
        })

    out_fields = fields + ["ai_suggested_relevance_label", "ai_reasoning", "judgment_provenance"]
    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=out_fields)
        writer.writeheader()
        writer.writerows(pending)
        writer.writerows(human_output_rows)

    # Use only finalized human labels that belong to this configuration's result set.
    d_results_by_query = {
        r["query_id"]: r for r in query_results
        if r["configuration"] == "D_current_hybrid_RRF"
    }
    labels_by_query = defaultdict(dict)
    for row in pending:
        labels_by_query[row["query_id"]][int(row["rank"])] = int(row["ai_suggested_relevance_label"])
    for row in pool:
        if "D_current_hybrid_RRF" not in row.get("retrieved_by_configurations", ""):
            continue
        value = row.get("final_relevance_label", "").strip()
        if value in {"0", "1", "2"}:
            result = d_results_by_query.get(row["query_id"], {})
            try:
                ranks = json.loads(result.get("retrieved_chunk_ids", "[]"))
                chunk_rank = ranks.index(row.get("chunk_id", "")) + 1
            except (ValueError, json.JSONDecodeError):
                continue
            labels_by_query[row["query_id"]][chunk_rank] = int(value)

    query_meta = {}
    for row in query_results:
        if row["configuration"] == "D_current_hybrid_RRF":
            query_meta[row["query_id"]] = row
    crops = ("rice", "cotton", "maize", "groundnut", "soybean")

    def aggregate(query_ids):
        rr, precision, pool_recall = [], [], []
        relevant_total = 0
        relevant_hits = 0
        for query_id in query_ids:
            ranked = labels_by_query.get(query_id, {})
            rel_ranks = [rank for rank, label in ranked.items() if label >= 1]
            relevant_total += len(rel_ranks)
            relevant_hits += len([rank for rank in rel_ranks if rank <= 5])
            rr.append(1 / min(rel_ranks) if rel_ranks else 0.0)
            # P@5 uses a fixed denominator even when fewer than five documents return.
            precision.append(sum(1 for rank in rel_ranks if rank <= 5) / 5)
            pool_recall.append(
                sum(1 for rank in rel_ranks if rank <= 5) / len(rel_ranks)
                if rel_ranks else None
            )
        valid_recalls = [v for v in pool_recall if v is not None]
        return {
            "query_count": len(query_ids),
            "queries_with_at_least_one_relevant_result": sum(
                bool([v for v in labels_by_query.get(q, {}).values() if v >= 1])
                for q in query_ids
            ),
            "mrr_at_5": round(sum(rr) / len(rr), 4) if rr else None,
            "precision_at_5": round(sum(precision) / len(precision), 4) if precision else None,
            "pool_relative_recall_at_5": round(sum(valid_recalls) / len(valid_recalls), 4) if valid_recalls else None,
            "pool_relative_recall_queries_with_relevant_labels": len(valid_recalls),
            "retrieved_relevant_pairs_in_judged_pool": relevant_total,
            "relevant_pairs_retrieved_at_5": relevant_hits,
        }

    all_ids = sorted(query_meta)
    per_crop = {}
    for crop in crops:
        ids = sorted(q for q, row in query_meta.items() if row["crop"].lower() == crop)
        per_crop[crop] = aggregate(ids)
    all_judgment_labels = Counter(int(r["ai_suggested_relevance_label"]) for r in pending)
    human_labels = Counter(
        int(row["final_relevance_label"])
        for row in pool
        if "D_current_hybrid_RRF" in row.get("retrieved_by_configurations", "")
        and row.get("final_relevance_label", "").strip() in {"0", "1", "2"}
    )
    output_hash = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    metrics = {
        "title": "Provisional AI-evaluated current hybrid RRF relevance results",
        "evaluation_date": date.today().isoformat(),
        "status": "PROVISIONAL — AI-generated heuristic labels; not human-verified ground truth",
        "method": {
            "type": "Deterministic lexical/rule-based pair assessment using actual query and passage text",
            "labels": {"0": "not relevant", "1": "partially relevant", "2": "highly relevant"},
            "binary_relevance": "Labels 1 and 2 count as relevant for MRR@5 and Precision@5.",
            "factors": [
                "crop/source applicability and crop conflicts",
                "query-term and named-topic overlap",
                "intent-specific agricultural topic support",
                "explicit query requirements such as threshold, symptoms, timing, spacing, or maturity",
                "growth-stage and geography only when stated in the query/passage; benchmark items usually do not state a region",
            ],
            "limitations": [
                "This is a transparent deterministic heuristic, not a human review or a validated LLM judge.",
                "Lexical matching can miss paraphrases or over-credit keyword overlap; expert agronomic and regional applicability review is absent.",
                "The candidate set is the current system's returned top-five results, not an independently judged corpus pool.",
            ],
        },
        "source_counts": {
            "benchmark_queries": len(query_meta),
            "pending_pairs_ai_labeled": len(pending),
            "judged_pairs_written": len(pending) + len(human_output_rows),
            "pending_label_distribution": {str(k): all_judgment_labels.get(k, 0) for k in range(3)},
            "existing_human_labels_used_for_metrics": sum(human_labels.values()),
            "existing_human_label_distribution": {str(k): human_labels.get(k, 0) for k in range(3)},
            "queries_without_judged_returned_passages": sum(
                not bool(labels_by_query.get(q)) for q in all_ids
            ),
        },
        "overall": aggregate(all_ids),
        "per_crop": per_crop,
        "metric_interpretation": {
            "mrr_at_5": "Macro-average over all 50 benchmark queries; empty/no-relevant results contribute zero.",
            "precision_at_5": "Macro-average over all 50 queries with a fixed denominator of 5.",
            "pool_relative_recall_at_5": "Conditional recall against relevant labels in the judged D top-five pool only; not corpus-wide Recall@5 and incomplete for queries without a labeled relevant item.",
            "standard_recall_at_5": None,
            "reason_standard_recall_unavailable": "The benchmark has no independent complete relevant-passage ground-truth pool; D-only retrieved candidates cannot establish corpus-wide relevant items.",
        },
        "reproducibility": {
            "script": "scripts/evaluation/score_hybrid_ai_annotations.py",
            "source_csv": str(SOURCE.relative_to(ROOT)),
            "existing_annotation_pool": str(POOL.relative_to(ROOT)),
            "query_results_csv": str(RESULTS.relative_to(ROOT)),
            "ai_judgments_csv": str(OUTPUT.relative_to(ROOT)),
            "ai_judgments_csv_sha256": output_hash,
            "runtime": "Python standard library; no network calls, model API, production database, or application writes",
            "top_k": 5,
            "query_count": 50,
        },
    }
    METRICS.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "csv": str(OUTPUT),
        "metrics": str(METRICS),
        "ai_label_distribution": metrics["source_counts"]["pending_label_distribution"],
        "human_label_distribution": metrics["source_counts"]["existing_human_label_distribution"],
        "overall": metrics["overall"],
        "per_crop": metrics["per_crop"],
    }, indent=2))


if __name__ == "__main__":
    main()
