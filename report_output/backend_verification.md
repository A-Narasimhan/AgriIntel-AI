# Backend Verification

Evidence date: 2026-11-29

## Routes

- `GET /health`: `app/api/routes.py:13-25`
- `POST /retrieve`: `app/api/retrieval.py:10-35`
- `POST /advisory`: `app/api/advisory.py:25-108`
- `GET /weather`: `app/api/advisory.py:111-116`
- `GET /interactions/export`: `app/api/advisory.py:119-161`
- `GET /interactions`: `app/api/advisory.py:164-196`
- `GET /crops`: `app/api/advisory.py:199-207`

## Context Extraction

Crop aliases, intent keywords, and growth-stage patterns are implemented in
`app/services/query_service.py`. Supported crops are also centralized in
`app/core/config.py`.

## Retrieval

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Vector store: persistent ChromaDB collection `agri_knowledge`
- Default retrieval mode: `enhanced`
- Default top-k: `4`
- Reranking: disabled by default
- Enhanced retrieval combines semantic and lexical candidates and applies reciprocal-rank
  fusion. The implementation is in `app/services/retrieval_service.py`.

## Evidence Validation

The advisory and retrieval paths apply crop, intent, stage, regional, structure, and
chemical-dose validation. Relevant implementations are in:

- `app/services/evidence_validation.py`
- `app/services/retrieval_service.py`
- `app/services/llm_service.py`

Evidence coverage is reported as `supported`, `partial`, or `insufficient`.

## Weather

Open-Meteo geocoding and forecast endpoints are implemented in
`app/services/weather_service.py`. Current and forecast fields are:
temperature, humidity, precipitation, weather code, wind speed, daily maximum/minimum
temperature, and daily precipitation. Missing locations and API failures return an
unavailable weather context instead of stopping the advisory pipeline.

## Interaction Persistence

SQLite table and export implementation: `app/services/dataset_service.py`.

Stored fields:

- `interaction_id`
- `timestamp`
- `query`
- `crop`
- `location`
- `intent`
- `crop_stage`
- `weather_summary`
- `advisory`
- `evidence_grounded`
- `source_count`
- `raw_sources_json`

## Tests

Fresh command: `python -m pytest -q`

Fresh result: `174 passed, 1 warning`.

No test result is interpreted as evidence of agronomic correctness.

## Limitations

- Default LLM provider is `mock`; external provider/model use is environment-dependent.
- Reranker code exists but is disabled in configuration.
- The scanned cotton PBW leaflet is registered as requiring OCR and pending OCR status.
- Human annotation and field validation remain [TEAM TO VERIFY].
