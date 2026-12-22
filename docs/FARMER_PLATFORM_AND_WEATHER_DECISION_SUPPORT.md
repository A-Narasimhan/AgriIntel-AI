# Farmer Platform & Weather-Aware Decision Support

This document describes the farmer authentication platform, private dashboard/history, intent-aware weather integration, and weather-aware irrigation decision-support module added to AgriIntel AI.

## Database Architecture (Shared SQLite)

All persistence reuses the existing SQLite database configured by `settings.sqlite_db_path` (`data/interactions.db`). No duplicate database is created.

- **`farmers`**: stores registered farmer accounts (`farmer_id`, unique lowercased `email`, `full_name`, `password_hash`, `phone`, `location`, `state`, `preferred_crops_json`, `farm_size_acres`, `is_active`, `created_at`, `updated_at`).
- **`auth_tokens`**: stores opaque Bearer session tokens strictly as SHA-256 digests (`token_hash`, `farmer_id` FK with `ON DELETE CASCADE`, `created_at`, `expires_at`, `revoked`, `revoked_at`).
- **`farmer_interactions`** (extended in-place via safe `ALTER TABLE` migration): adds nullable `farmer_id`, `weather_policy`, and `irrigation_decision_json` columns while keeping existing rows and the 12-column CSV export schema unchanged.

## Security Guarantees

- Passwords are never stored or returned in plaintext. Hashing uses `hashlib.pbkdf2_hmac("sha256", ...)` with a random 16-byte salt and `hmac.compare_digest` verification (default 260,000 iterations).
- Session tokens are generated with `secrets.token_urlsafe(32)` and stored only as SHA-256 hashes.
- Logout immediately revokes the active token. Changing password revokes all other active tokens for the account.
- Expired or invalid tokens return `401 Unauthorized` (including when sent to shared endpoints like `POST /advisory` or `POST /decision-support/irrigation`).
- Sliding-window rate limiting protects `POST /auth/login` (keyed by client IP + normalized email) and `POST /auth/register` (keyed by client IP), returning `429 Too Many Requests` with a `Retry-After` header.
- Cross-farmer isolation: every `/farmer/*` endpoint strictly filters by `current_farmer.farmer_id`. Accessing or deleting another farmer's `interaction_id` returns `404 Not Found`.
- Public dataset endpoints (`GET /interactions`, `GET /interactions/export`) exclude private farmer-owned rows (`farmer_id IS NULL`).

## API Endpoints

### Authentication (`/auth`)
- `POST /auth/register` — Register farmer account (`201 Created`). Rejects duplicate email (`409`), weak passwords (`400`), or unsupported crops (`400`).
- `POST /auth/login` — Authenticate and issue Bearer token. Generic `401` on invalid credentials.
- `POST /auth/logout` — Revoke active Bearer token.
- `GET /auth/me` — Return safe authenticated `FarmerProfile`.

### Farmer Profile, Dashboard & Private History (`/farmer`)
- `GET /farmer/profile` / `PUT /farmer/profile` — View and update editable profile fields (`full_name`, `phone`, `location`, `state`, `preferred_crops`, `farm_size_acres`).
- `POST /farmer/change-password` — Update password and revoke other active sessions.
- `GET /farmer/dashboard` — Account stats (`total_interactions`, `grounded_interactions`, `irrigation_decisions_count`, `crops_queried`, `intents_queried`, `last_interaction_at`) plus recent interactions/advisories.
- `GET /farmer/interactions` — Paginated private history with combinable filters: `search`, `crop`, `intent`, `evidence_grounded`, `date_from`, `date_to`.
- `GET /farmer/interactions/{interaction_id}` — Fetch single owned interaction (`404` otherwise).
- `DELETE /farmer/interactions/{interaction_id}` — Delete single owned interaction (`404` otherwise).

### Intent-Aware Weather Policy
Implemented in `app/services/weather_policy.py` and applied inside `POST /advisory`:

| Query Type | Behaviour |
|---|---|
| Disease identification | Skips generic weather by default (`skipped_not_relevant`); attaches disclaimer that weather cannot diagnose crop diseases. |
| Irrigation | Always relevant; fetches Open-Meteo current + 3-day forecast when location is provided. |
| Harvesting | Fetches weather for harvest planning/timing/drying queries; skips for static maturity indicator questions. |
| Pesticide spraying | Always evaluates wind and rain risk (`favorable`, `caution_wind`, `avoid_rain`, `unknown`), including on disease/pest spray questions. |
| Fertilizer / nutrient management | Fetches weather only when timing/application/weather cues are present; skips for static deficiency or dose lookups. |

### Irrigation Decision Support (`/decision-support/irrigation`)
Implemented in `app/services/irrigation_decision_service.py` and also embedded automatically in `POST /advisory` when intent includes `irrigation`.

Outcomes (strictly one of):
1. **`irrigation_recommended`** (`Irrigation recommended`) — Supported agronomic evidence + dry 3-day forecast (`< 2.0 mm`) + known current precipitation (`< 2.0 mm`) + critical/moisture-sensitive stage. Always instructs farmer to verify root-zone soil moisture in the field.
2. **`irrigation_can_be_deferred`** (`Irrigation can potentially be deferred`) — Only when retrieved agronomic evidence explicitly supports deferral/withholding for that crop and growth stage, paired with either maturity-stage withholding guidance or active rain (`>= 2.0 mm`) / significant 3-day forecast rain (`>= 10.0 mm`, or `>= 5.0 mm` at `>= 60%` peak probability).
3. **`additional_information_required`** (`Additional information required`) — Missing growth stage, missing location, unavailable/incomplete weather forecast, missing current precipitation (`None`, never treated as `0.0 mm`), missing agronomic evidence, rainfall observed/forecasted without crop- and stage-specific deferral evidence, or ambiguous rainfall forecast (`2.0–10.0 mm` without high probability).

Safety invariants:
- Never invents soil moisture percentages or sensor readings.
- Always returns `soil_moisture_notice` stating no sensor reading is available.
- Never recommends or defers irrigation based solely on rainfall forecasts without retrieved crop-specific agronomic evidence.
- Every response includes `rules_evaluated`, `reasons`, `next_steps`, `missing_inputs`, and cited `sources`.

## Frontend Views

- **Advisory** — Existing advisory workbench enhanced with intent-aware weather badges, spraying wind/rain warnings, 3-day forecast tiles, disease weather disclaimers, and embedded irrigation decision card.
- **Irrigation Support** — Dedicated form calling `POST /decision-support/irrigation` (auto-fills saved farmer location).
- **Dashboard** — KPI cards, crop/intent breakdown, search & filterable private history, expandable advisory/citations, and delete action.
- **Profile** — Edit farm profile and change password.
- **Sign In / Register** — Salted PBKDF2-backed authentication with Bearer session management.

## Configuration

Optional environment variables (defaults in `app/core/config.py`):
- `AUTH_TOKEN_TTL_HOURS=24`
- `PASSWORD_MIN_LENGTH=8`
- `PBKDF2_ITERATIONS=260000`
