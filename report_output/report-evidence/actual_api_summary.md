# Actual API Summary

| Method | Path | Request | Response |
|---|---|---|---|
| GET | `/health` | None | `status`, `app_name`, `version`, `environment` |
| POST | `/retrieve` | `query`, optional `crop`, `top_k` (1-20), `location` | `query`, `crop`, `results`, `total_found` |
| POST | `/advisory` | `query` (required), optional `crop`, `location`, `crop_stage` | interaction metadata, detected context, evidence status, weather, advisory, and sources |
| GET | `/weather` | `location` query parameter | temperature, humidity, precipitation, wind, condition, 3-day summary and availability |
| GET | `/crops` | None | supported crops, count, embedding model, collection name |
| GET | `/interactions` | pagination and crop/intent/evidence filters | paginated interaction records |
| GET | `/interactions/export` | `format` (`jsonl` or `csv`) plus crop/intent/evidence filters | JSONL or CSV response |

Source: `app/api/routes.py`, `app/api/retrieval.py`, `app/api/advisory.py`, `app/core/schemas.py`.
