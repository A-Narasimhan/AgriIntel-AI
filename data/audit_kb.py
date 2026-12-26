"""
Agricultural Knowledge Base Audit Script (Phase 1 — Read-Only).

Validates:
1. data/knowledge_base/sources.json strict JSON syntax and duplicate keys.
2. Source PDF existence, extractability, page counts, and 5-crop coverage.
3. Existing ChromaDB index (opened strictly read-only via SQLite URI ?mode=ro):
   - Chunk counts by crop and source (including registered PDFs with 0 chunks)
   - Metadata completeness across required fields
   - Duplicate chunks (within-source and cross-source)
   - Corrupted Unicode characters (especially U+03D0, U+FB00-U+FB06, U+FFFD)
   - Tiny (<40 / <100 chars) and oversized (>1000 / >1200 chars) chunks
   - Continuation chunk boundary quality
   - Potentially irrelevant or mis-tagged chunks (heuristic keyword check)

Does NOT modify PDFs, ChromaDB, or interactions.db.
Optionally writes a reproducible JSON audit report to data/evaluation/kb_audit_report.json.
"""

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
import argparse
import json
import re
import sqlite3
import sys

import pymupdf

# Set encoding for Windows console output
if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

SOURCES_PATH = REPO_ROOT / "data" / "knowledge_base" / "sources.json"
KB_DIR = REPO_ROOT / "data" / "knowledge_base"
CHROMA_SQLITE_PATH = REPO_ROOT / "data" / "chroma" / "chroma.sqlite3"
DEFAULT_REPORT_PATH = REPO_ROOT / "data" / "evaluation" / "kb_audit_report.json"

TARGET_CROPS = ["rice", "cotton", "maize", "groundnut", "soybean"]
REQUIRED_CHUNK_FIELDS = [
    "chroma:document",
    "crop",
    "source",
    "title",
    "institution",
    "year",
    "topic",
    "page",
    "chunk_index",
]

CORRUPTED_CHAR_RE = re.compile(r"[\ufb00-\ufb06\u03d0\ufffd]")

CROP_KEYWORD_PATTERNS = {
    "rice": re.compile(r"\b(rice|paddy|oryza|dhan)\b", re.I),
    "cotton": re.compile(r"\b(cotton|kapas|gossypium|bollworm)\b", re.I),
    "maize": re.compile(r"\b(maize|corn|zea mays|armyworm)\b", re.I),
    "groundnut": re.compile(r"\b(groundnut|peanut|arachis|tikka|pegging)\b", re.I),
    "soybean": re.compile(r"\b(soybean|soya|glycine max)\b", re.I),
}

NON_TARGET_DOMAIN_RE = re.compile(
    r"\b(fisheries|aquaculture|pond|poultry|broiler|dairy|cattle|buffalo|goat|"
    r"sheep|pig|swine|horticulture|mango|banana|coconut|cashew|cassava|yam|"
    r"radish|potato|tomato|onion|brinjal|chilli|turmeric|ginger|apple|grape|"
    r"tea|coffee|sugarcane|jute)\b",
    re.I,
)


def dict_raise_on_duplicates(ordered_pairs):
    d = {}
    for k, v in ordered_pairs:
        if k in d:
            raise ValueError(f"Duplicate key detected in JSON object: {k}")
        d[k] = v
    return d


def load_chroma_chunks_readonly(sqlite_path: Path) -> List[Dict[str, Any]]:
    """Read all indexed chunks and metadata from ChromaDB strictly read-only."""
    uri = f"file:{sqlite_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        cur = conn.cursor()
        rows = cur.execute(
            """
            SELECT e.embedding_id,
                   MAX(CASE WHEN m.key='chroma:document' THEN m.string_value END) AS doc,
                   MAX(CASE WHEN m.key='crop' THEN m.string_value END) AS crop,
                   MAX(CASE WHEN m.key='source' THEN m.string_value END) AS source,
                   MAX(CASE WHEN m.key='title' THEN m.string_value END) AS title,
                   MAX(CASE WHEN m.key='institution' THEN m.string_value END) AS institution,
                   MAX(CASE WHEN m.key='year' THEN m.int_value END) AS year,
                   MAX(CASE WHEN m.key='topic' THEN m.string_value END) AS topic,
                   MAX(CASE WHEN m.key='page' THEN m.int_value END) AS page,
                   MAX(CASE WHEN m.key='chunk_index' THEN m.int_value END) AS chunk_index
            FROM embeddings e
            JOIN embedding_metadata m ON e.id = m.id
            GROUP BY e.id
            ORDER BY e.id
            """
        ).fetchall()
    finally:
        conn.close()

    chunks: List[Dict[str, Any]] = []
    for row in rows:
        chunks.append(
            {
                "id": row[0],
                "chroma:document": row[1],
                "crop": row[2],
                "source": row[3],
                "title": row[4],
                "institution": row[5],
                "year": row[6],
                "topic": row[7],
                "page": row[8],
                "chunk_index": row[9],
            }
        )
    return chunks


def analyze_chunks(
    chunks: List[Dict[str, Any]],
    registered_filenames: List[str],
    tiny_threshold: int = 40,
    short_threshold: int = 100,
    oversized_threshold: int = 1000,
    severe_oversized_threshold: int = 1200,
) -> Dict[str, Any]:
    """Compute read-only quality, duplicate, Unicode, length, and relevance diagnostics."""
    total = len(chunks)
    if total == 0:
        return {"total_chunks": 0, "status": "empty_vector_store"}

    # 1. Counts by crop and source
    by_crop = Counter(c.get("crop") or "<missing>" for c in chunks)
    by_source = Counter(c.get("source") or "<missing>" for c in chunks)
    zero_chunk_sources = sorted(f for f in registered_filenames if by_source.get(f, 0) == 0)

    # 2. Metadata completeness
    missing_fields: Dict[str, int] = {}
    for field in REQUIRED_CHUNK_FIELDS:
        missing_count = sum(1 for c in chunks if c.get(field) is None or c.get(field) == "")
        missing_fields[field] = missing_count
    institutions = Counter(c.get("institution") or "<missing>" for c in chunks)
    years = Counter(str(c.get("year")) if c.get("year") is not None else "<missing>" for c in chunks)

    # 3. Duplicate chunk detection (exact text match)
    by_text: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in chunks:
        txt = c.get("chroma:document") or ""
        by_text[txt].append(c)

    dup_groups = [locs for locs in by_text.values() if len(locs) > 1]
    same_source_dup_groups = [
        locs for locs in dup_groups if len(set(x.get("source") for x in locs)) == 1
    ]
    cross_source_dup_groups = [
        locs for locs in dup_groups if len(set(x.get("source") for x in locs)) > 1
    ]
    extra_dup_copies = sum(len(locs) - 1 for locs in dup_groups)

    shared_chunks_by_source = Counter()
    for locs in cross_source_dup_groups:
        for item in locs:
            shared_chunks_by_source[item.get("source") or "<missing>"] += 1

    duplicate_ratio_by_source = {
        src: {
            "shared_chunks": shared_chunks_by_source.get(src, 0),
            "total_chunks": cnt,
            "shared_percent": round(shared_chunks_by_source.get(src, 0) * 100.0 / cnt, 1),
        }
        for src, cnt in sorted(by_source.items())
    }

    # 4. Corrupted Unicode detection (especially U+03D0)
    corrupted_char_counts = Counter()
    affected_chunk_count = 0
    u03d0_by_source = Counter()
    u03d0_words = Counter()
    for c in chunks:
        txt = c.get("chroma:document") or ""
        hits = CORRUPTED_CHAR_RE.findall(txt)
        if hits:
            affected_chunk_count += 1
            for ch in hits:
                corrupted_char_counts[f"{ch} (U+{ord(ch):04X})"] += 1
        u03d0_tokens = re.findall(r"\S*\u03d0\S*", txt)
        if u03d0_tokens:
            u03d0_by_source[c.get("source") or "<missing>"] += len(u03d0_tokens)
            for tok in u03d0_tokens:
                u03d0_words[tok.strip(".,;:()[]{}\"'").lower()] += 1

    # 5. Tiny, short, oversized chunks & boundary quality
    lengths = [len(c.get("chroma:document") or "") for c in chunks]
    tiny_chunks = [
        {
            "id": c["id"],
            "crop": c["crop"],
            "source": c["source"],
            "page": c["page"],
            "length": len(c.get("chroma:document") or ""),
            "preview": (c.get("chroma:document") or "")[:120],
        }
        for c in chunks
        if len(c.get("chroma:document") or "") < tiny_threshold
    ]
    short_chunks = [c for c in chunks if len(c.get("chroma:document") or "") < short_threshold]
    oversized_chunks = [
        {
            "id": c["id"],
            "crop": c["crop"],
            "source": c["source"],
            "page": c["page"],
            "length": len(c.get("chroma:document") or ""),
            "preview": (c.get("chroma:document") or "")[:120],
        }
        for c in chunks
        if len(c.get("chroma:document") or "") > oversized_threshold
    ]
    severe_oversized_count = sum(1 for l in lengths if l > severe_oversized_threshold)

    continuation_chunks = [c for c in chunks if (c.get("chunk_index") or 0) > 0]
    lowercase_starts = sum(
        1
        for c in continuation_chunks
        if (c.get("chroma:document") or "") and (c.get("chroma:document") or "")[0].islower()
    )

    # 6. Heuristic relevance / potential mis-tagging check
    relevance_by_crop: Dict[str, Any] = {}
    for crop in sorted(by_crop.keys()):
        crop_chunks = [c for c in chunks if (c.get("crop") or "") == crop]
        own_pat = CROP_KEYWORD_PATTERNS.get(crop)
        own_hits = 0
        other_crop_only: List[Dict[str, Any]] = []
        non_target_only: List[Dict[str, Any]] = []

        for c in crop_chunks:
            txt = c.get("chroma:document") or ""
            has_own = bool(own_pat.search(txt)) if own_pat else False
            if has_own:
                own_hits += 1
                continue

            other_crops = [
                oc for oc, pat in CROP_KEYWORD_PATTERNS.items() if oc != crop and pat.search(txt)
            ]
            if other_crops:
                other_crop_only.append(
                    {
                        "id": c["id"],
                        "source": c["source"],
                        "page": c["page"],
                        "mentioned_crops": other_crops,
                        "preview": txt.replace("\n", " ")[:120],
                    }
                )
            elif NON_TARGET_DOMAIN_RE.search(txt):
                non_target_only.append(
                    {
                        "id": c["id"],
                        "source": c["source"],
                        "page": c["page"],
                        "preview": txt.replace("\n", " ")[:120],
                    }
                )

        n = len(crop_chunks)
        relevance_by_crop[crop] = {
            "total_chunks": n,
            "mentions_own_crop": own_hits,
            "mentions_own_crop_percent": round(own_hits * 100.0 / n, 1) if n else 0.0,
            "other_target_crop_only_count": len(other_crop_only),
            "non_target_domain_only_count": len(non_target_only),
            "sample_other_crop_only": other_crop_only[:3],
            "sample_non_target_only": non_target_only[:3],
        }

    return {
        "total_chunks": total,
        "counts_by_crop": dict(sorted(by_crop.items())),
        "counts_by_source": dict(sorted(by_source.items())),
        "registered_sources_with_zero_chunks": zero_chunk_sources,
        "metadata_completeness": {
            "missing_counts_by_field": missing_fields,
            "all_required_fields_present": all(v == 0 for v in missing_fields.values()),
            "institutions": dict(institutions.most_common()),
            "years": dict(years.most_common()),
        },
        "duplicates": {
            "unique_duplicate_text_groups": len(dup_groups),
            "same_source_duplicate_groups": len(same_source_dup_groups),
            "cross_source_duplicate_groups": len(cross_source_dup_groups),
            "extra_duplicate_chunk_copies": extra_dup_copies,
            "by_source": duplicate_ratio_by_source,
        },
        "unicode_corruption": {
            "affected_chunks": affected_chunk_count,
            "affected_percent": round(affected_chunk_count * 100.0 / total, 1),
            "char_counts": dict(corrupted_char_counts.most_common()),
            "u03d0_token_counts_by_source": dict(u03d0_by_source.most_common()),
            "top_u03d0_tokens": [
                {"token": tok, "count": cnt} for tok, cnt in u03d0_words.most_common(20)
            ],
        },
        "chunk_lengths": {
            "min": min(lengths),
            "max": max(lengths),
            "avg": round(sum(lengths) / total, 1),
            "below_40_count": len(tiny_chunks),
            "below_100_count": len(short_chunks),
            "above_1000_count": len(oversized_chunks),
            "above_1200_count": severe_oversized_count,
            "tiny_chunks": tiny_chunks,
            "oversized_chunks": oversized_chunks,
            "continuation_chunks": len(continuation_chunks),
            "continuation_lowercase_starts": lowercase_starts,
            "continuation_lowercase_start_percent": round(
                lowercase_starts * 100.0 / len(continuation_chunks), 1
            )
            if continuation_chunks
            else 0.0,
        },
        "heuristic_relevance_by_crop": relevance_by_crop,
        "limitations": [
            "Crop/off-topic flagging uses keyword heuristics only; general agronomy chunks "
            "may validly omit the crop name on continuation pages.",
            "ChromaDB inspection is strictly read-only via SQLite URI (?mode=ro) and does "
            "not modify vector data or trigger re-ingestion.",
        ],
    }


def run_audit(save_report: bool = True, report_path: Path = DEFAULT_REPORT_PATH) -> Dict[str, Any]:
    print("=" * 68)
    print("AGRICULTURAL KNOWLEDGE BASE AUDIT (PHASE 1 — READ-ONLY)")
    print("=" * 68)

    # 1. Validate JSON strict syntax & duplicate key check
    print("\n--- 1. Validating sources.json syntax & key uniqueness ---")
    try:
        with open(SOURCES_PATH, "r", encoding="utf-8") as f:
            registry = json.load(f, object_pairs_hook=dict_raise_on_duplicates)
        print("SUCCESS: sources.json is valid strict JSON with zero duplicate keys.")
    except Exception as e:
        print(f"FAILED: sources.json JSON validation error: {e}")
        sys.exit(1)

    # 2. Audit each document listed in sources.json
    sources = registry.get("sources", [])
    institutions = registry.get("institutions", {})
    print(f"\n--- 2. Auditing {len(sources)} Registered Document Metadata Entries ---")

    verified_docs = []
    rejected_docs = []
    crop_doc_counts = {c: 0 for c in TARGET_CROPS}

    for idx, src in enumerate(sources, 1):
        crop = src.get("crop")
        filename = src.get("filename")
        title = src.get("title")
        inst = src.get("institution")
        year = src.get("year")
        url = src.get("source_url")

        print(f"\n[{idx}] Source ID: {src.get('source_id')}")
        print(f"    Crop: {crop} | Filename: {filename}")
        print(f"    Title: {title}")
        print(f"    Institution: {inst} ({institutions.get(inst, 'N/A')})")
        print(f"    Year: {year} | URL: {url}")

        pdf_path = KB_DIR / crop / filename
        if not pdf_path.exists():
            print(f"    CRITICAL FAILURE: File does NOT exist at {pdf_path}")
            rejected_docs.append({"filename": filename, "reason": "File missing"})
            continue

        try:
            doc = pymupdf.open(str(pdf_path))
            page_count = len(doc)
            page_lens = [len(p.get_text().strip()) for p in doc]
            total_text_len = sum(page_lens)
            low_text_pages = sum(1 for l in page_lens if l < 40)
            doc.close()

            if total_text_len == 0 and page_count <= 1:
                print(
                    f"    WARNING/NOTICE: 0 text characters extracted "
                    f"(Scanned Image PDF: {page_count} page(s))."
                )
                print(
                    "    Status: Accepted in registry as historical leaflet, "
                    "but generates 0 text vector chunks."
                )

            size_kb = round(pdf_path.stat().st_size / 1024, 1)
            print(
                f"    Verification: File exists ({size_kb} KB, {page_count} pages, "
                f"{low_text_pages} pages <40 chars, {total_text_len} text chars)."
            )
            verified_docs.append(
                {
                    "crop": crop,
                    "filename": filename,
                    "title": title,
                    "institution": inst,
                    "year": year,
                    "size_kb": size_kb,
                    "pages": page_count,
                    "pages_under_40_chars": low_text_pages,
                    "text_chars": total_text_len,
                    "url": url,
                }
            )
            if crop in crop_doc_counts:
                crop_doc_counts[crop] += 1
        except Exception as e:
            print(f"    CRITICAL FAILURE: Failed to parse PDF: {e}")
            rejected_docs.append({"filename": filename, "reason": f"PDF read error: {e}"})

    # 3. Check 5 crop coverage requirement
    print("\n--- 3. Verifying 5 Crop Coverage ---")
    missing_crops = [c for c, count in crop_doc_counts.items() if count == 0]
    if missing_crops:
        print(f"FAILED: Missing documents for crops: {missing_crops}")
    else:
        print("SUCCESS: All 5 crops have verified genuine agricultural PDF documents.")
        for c, count in crop_doc_counts.items():
            print(f"  - {c.capitalize()}: {count} document(s)")

    # 4. Read-only ChromaDB Audit
    print("\n--- 4. Read-Only ChromaDB Index Audit ---")
    chroma_report: Dict[str, Any] = {}
    if not CHROMA_SQLITE_PATH.exists():
        print(f"WARNING: ChromaDB SQLite file not found at {CHROMA_SQLITE_PATH}")
        chroma_report = {"status": "missing"}
    else:
        registered_files = [s.get("filename") for s in sources if s.get("filename")]
        chunks = load_chroma_chunks_readonly(CHROMA_SQLITE_PATH)
        chroma_report = analyze_chunks(chunks, registered_filenames=registered_files)

        print(f"Total Indexed Chunks: {chroma_report['total_chunks']}")
        print(f"By Crop: {chroma_report['counts_by_crop']}")
        print("By Source:")
        for src, cnt in chroma_report["counts_by_source"].items():
            print(f"  - {src}: {cnt}")
        if chroma_report["registered_sources_with_zero_chunks"]:
            print(
                f"Registered PDFs with 0 indexed chunks: "
                f"{chroma_report['registered_sources_with_zero_chunks']}"
            )

        meta = chroma_report["metadata_completeness"]
        print(
            f"\nMetadata Complete (all 9 fields): {meta['all_required_fields_present']} "
            f"| Missing: {meta['missing_counts_by_field']}"
        )
        print(f"Institutions: {meta['institutions']} | Years: {meta['years']}")

        dups = chroma_report["duplicates"]
        print(
            f"\nDuplicates: {dups['unique_duplicate_text_groups']} groups "
            f"(same-source: {dups['same_source_duplicate_groups']}, "
            f"cross-source: {dups['cross_source_duplicate_groups']}, "
            f"extra copies: {dups['extra_duplicate_chunk_copies']})"
        )
        for src, info in dups["by_source"].items():
            if info["shared_chunks"] > 0:
                print(
                    f"  - {src}: {info['shared_chunks']}/{info['total_chunks']} "
                    f"({info['shared_percent']}%) shared across sources"
                )

        uni = chroma_report["unicode_corruption"]
        print(
            f"\nUnicode Corruption: {uni['affected_chunks']}/{chroma_report['total_chunks']} "
            f"chunks ({uni['affected_percent']}%) | Chars: {uni['char_counts']}"
        )
        print(f"U+03D0 by source: {uni['u03d0_token_counts_by_source']}")
        top_toks = ", ".join(f"{t['token']} ({t['count']})" for t in uni["top_u03d0_tokens"][:10])
        print(f"Top U+03D0 tokens: {top_toks}")

        lens = chroma_report["chunk_lengths"]
        print(
            f"\nChunk Lengths: min={lens['min']}, max={lens['max']}, avg={lens['avg']} | "
            f"<40 chars: {lens['below_40_count']}, <100 chars: {lens['below_100_count']}, "
            f">1000 chars: {lens['above_1000_count']}, >1200 chars: {lens['above_1200_count']}"
        )
        print(
            f"Continuation lowercase starts: {lens['continuation_lowercase_starts']}/"
            f"{lens['continuation_chunks']} ({lens['continuation_lowercase_start_percent']}%)"
        )
        for item in lens["tiny_chunks"]:
            print(f"  [TINY] {item['id']} (len={item['length']}): {item['preview']!r}")
        for item in lens["oversized_chunks"]:
            print(f"  [OVERSIZED] {item['id']} (len={item['length']}): {item['preview'][:80]!r}...")

        print("\nHeuristic In-Crop Relevance Check:")
        for crop, info in chroma_report["heuristic_relevance_by_crop"].items():
            print(
                f"  - {crop}: own-crop mention {info['mentions_own_crop']}/{info['total_chunks']} "
                f"({info['mentions_own_crop_percent']}%) | other-crop-only: "
                f"{info['other_target_crop_only_count']} | non-target-domain-only: "
                f"{info['non_target_domain_only_count']}"
            )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sources_json_valid": True,
        "verified_documents_count": len(verified_docs),
        "rejected_documents_count": len(rejected_docs),
        "verified_documents": verified_docs,
        "rejected_documents": rejected_docs,
        "crop_document_counts": crop_doc_counts,
        "chromadb_audit": chroma_report,
    }

    if save_report:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\nSaved audit report to: {report_path}")

    print("\nSummary of Document Audit:")
    print(f"  Verified Documents: {len(verified_docs)}")
    print(f"  Rejected Documents: {len(rejected_docs)}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Read-only AgriIntel AI Knowledge Base Audit")
    parser.add_argument("--no-save", action="store_true", help="Do not write JSON report file")
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH, help="JSON report output path")
    args = parser.parse_args()
    run_audit(save_report=not args.no_save, report_path=args.output)


if __name__ == "__main__":
    main()
