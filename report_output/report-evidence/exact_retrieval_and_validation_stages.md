# Exact Retrieval and Evidence-Validation Stages

1. Query context extraction: crop aliases, intent keywords, and growth-stage patterns in `app/services/query_service.py`.
2. Semantic retrieval: embeddings with `sentence-transformers/all-MiniLM-L6-v2` and ChromaDB in `app/services/retrieval_service.py`.
3. Lexical retrieval/hybrid fusion: lexical candidate index and reciprocal-rank fusion in `app/services/retrieval_service.py`; enhanced mode is active by default.
4. Crop filtering and previous-chunk context handling: `app/rag/metadata.py` and `app/services/retrieval_service.py`.
5. Intent, named-disease/pest, task, and stage relevance checks.
6. Regional scope detection and location/applicability matching.
7. Rejection of non-advisory structure, contents fragments, malformed OCR dates, and unsupported cross-crop content.
8. Chemical-dose sanitization and incomplete recommendation withholding in `app/services/llm_service.py`.
9. Intent coverage classification into `supported`, `partial`, or `insufficient`.
10. Optional cross-encoder reranking is configured but disabled by default (`reranker_enabled=False`).

Source line anchors should be captured directly from repository views; this file summarizes only source-proven behavior.
