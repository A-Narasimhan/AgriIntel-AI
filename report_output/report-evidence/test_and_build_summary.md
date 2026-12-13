# Fresh Verification

- Commit: `b8583b366181c95cfa050832048cef6fbe28f43a`
- Branch: `integration/audit-consolidated`
- Working tree status:

```
M app/api/advisory.py
 M app/core/schemas.py
 M app/rag/metadata.py
 M app/services/llm_service.py
 M app/services/retrieval_service.py
 M frontend/src/components/AdvisoryCard.jsx
 M frontend/src/components/ResponseContextCard.jsx
 M frontend/src/index.css
 M scripts/evaluate_retrieval.py
 M tests/test_advisory_pipeline.py
 M tests/test_evaluate_retrieval.py
 M tests/test_retrieval_service.py
?? BASELINE_KB_RECONCILIATION_20261030.md
?? CHROMADB_ID_DRIFT_ANALYSIS_20261030.md
?? KB_INGESTION_ARCHITECTURE_PROPOSAL.md
?? app/services/evidence_validation.py
?? app/services/llm_service.py.bak
?? data/baseline_vector_inventory_20261030.json
?? data/chroma_backup_20261015_185618/
?? data/chroma_id_drift_analysis_20261030.json
?? data/chroma_rollback/
?? data/evaluation/RETRIEVAL_FAILURE_ANALYSIS.md
?? data/evaluation/annotation_review/
?? data/evaluation/configured_results/
?? data/evaluation/pilot_25_queries.json
?? data/evaluation/pilot_results/
?? data/evaluation/retrieval_annotation_template.csv
?? data/evaluation/retrieval_results.csv
?? data/evaluation/retrieval_results.json
?? data/evaluation/runs/
?? diagnostics/
?? docs/RETRIEVAL_EVALUATION_REPORT.md
?? docs/RETRIEVAL_QUALITY_AUDIT.md
?? docs/pilot_annotation_qc_summary.md
?? docs/research/
?? fix_llm_method.py
?? "ntent review_diff.txt"
?? report_output/
?? scripts/annotate_pilot.py
?? scripts/evaluate_publication_readiness.py
?? scripts/review_pilot_qc.py
?? tests/test_evaluate_publication_readiness.py
?? tests/test_human_qc_interface.py
```

- Backend command: `python -m pytest -q`
- Backend return code: `0`
- Backend result: `182 passed, 1 warning` from fresh pytest output; do not convert pass count into advisory accuracy.
- Frontend command: `cd frontend && npm run build`
- Frontend return code: `0`
- Frontend result: see `frontend_build_output.txt`.

Raw outputs are stored in `pytest_output.txt` and `frontend_build_output.txt`.
