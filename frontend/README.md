# AgriIntel AI frontend

## Run locally

Install dependencies with `npm install`, then start the Vite server with `npm run dev`. The development server proxies API paths to `http://localhost:8000`. Set `VITE_API_BASE` when the API is hosted at a different origin; otherwise requests use the same origin.

## Advisory API contract

The query form sends `POST /advisory` with a JSON body containing:

```json
{
  "query": "Farmer's natural-language question",
  "crop": "rice",
  "location": "Warangal",
  "crop_stage": "flowering"
}
```

`query` is required. `crop`, `location`, and `crop_stage` are included only when provided; the backend may infer the crop from the query.

The interface consumes the backend's `AdvisoryResponse` fields: `advisory`, `crop`, `crop_stage`, `location`, `intent`, `interaction_id`, `timestamp`, `query`, `weather`, `sources`, and `evidence_grounded`. Weather fields are rendered when present (`location`, `temperature`, `humidity`, `precipitation`, `wind_speed`, `condition`, `forecast_summary`, `is_available`, and `note`). Source fields follow `SourceReference` (`source_id`, `title`, `crop`, `institution`, `source_url`, `page`, `year`, `excerpt`, and `regional_scope`). Missing optional fields are not synthesized by the interface. Non-success HTTP responses display the API's `detail` when provided.

The backend's supported-crops endpoint is `GET /crops` and returns `supported_crops`; the query form offers rice, cotton, maize, groundnut, and soybean in line with the current API schema.

## Checks

- `npm run lint`
- `npm run build`
