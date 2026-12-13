from scripts.evaluation.prepare_hybrid_annotation import _prepare_rows


def test_hybrid_annotation_export_keeps_only_unjudged_top_five_passages():
    crops = ["rice", "cotton", "maize", "groundnut", "soybean"]
    results = []
    annotations = []
    for index in range(50):
        crop = crops[index // 10]
        query_id = f"q{index:02}"
        query = f"Question {query_id}"
        chunk_ids = [f"{query_id}-chunk-1", f"{query_id}-chunk-2"]
        results.append(
            {
                "query_id": query_id,
                "configuration": "D_current_hybrid_RRF",
                "crop": crop,
                "query": query,
                "intent": "disease",
                "retrieved_chunk_ids": f'["{chunk_ids[0]}","{chunk_ids[1]}"]',
            }
        )
        for rank in range(1, 3):
            chunk_id = f"{query_id}-chunk-{rank}"
            annotations.append(
                {
                    "query_id": query_id,
                    "chunk_id": chunk_id,
                    "query": query,
                    "crop": crop,
                    "intent": "disease",
                    "passage_text": f"Evidence passage {chunk_id}",
                    "source_document": "source.pdf",
                    "page": str(rank),
                    "final_relevance_label": (
                        "2" if query_id == "q00" and rank == 1 else ""
                    ),
                }
            )

    rows, counts = _prepare_rows(results, annotations)

    assert counts["queries"] == 50
    assert counts["top_five_passages"] == 100
    assert counts["already_finalized"] == 1
    assert counts["judgments_remaining"] == 99
    assert len(rows) == 99
    assert all(row["final_relevance_label"] == "" for row in rows)
    assert not any(
        row["query_id"] == "q00" and row["rank"] == "1" for row in rows
    )
    assert any(
        row["query_id"] == "q00"
        and row["rank"] == "2"
        and row["source"] == "source.pdf"
        and row["page"] == "2"
        for row in rows
    )
