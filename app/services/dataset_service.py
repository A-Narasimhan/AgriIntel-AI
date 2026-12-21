"""
Interaction dataset persistence service using SQLite.

Maintains a structured log of all farmer queries, crop contexts, weather snapshots,
grounded advisories, and source provenances for future evaluation and research.
"""

from typing import List, Optional, Dict, Any
import csv
import io
import json
import sqlite3
from pathlib import Path

from app.core.config import settings
from app.core.schemas import InteractionRecord, WeatherContext, SourceReference

# Maximum rows returned per page to avoid unbounded queries
_MAX_PAGE_SIZE = 200


def _safe_parse_sources(raw_json: Optional[str]) -> List[Dict[str, Any]]:
    """Parse raw_sources_json safely, returning [] on malformed or missing input."""
    if not raw_json:
        return []
    try:
        parsed = json.loads(raw_json)
        if isinstance(parsed, list):
            return parsed
        return []
    except (json.JSONDecodeError, TypeError, ValueError):
        return []


def _safe_parse_json_dict(raw_json: Optional[str]) -> Optional[Dict[str, Any]]:
    """Parse JSON object safely, returning None on malformed or missing input."""
    if not raw_json:
        return None
    try:
        parsed = json.loads(raw_json)
        if isinstance(parsed, dict):
            return parsed
        return None
    except (json.JSONDecodeError, TypeError, ValueError):
        return None


def _normalize_date_bound(value: Optional[str], end_of_day: bool = False) -> Optional[str]:
    """Normalize YYYY-MM-DD bounds to ISO strings for safe lexicographic comparison."""
    if not value or not value.strip():
        return None
    cleaned = value.strip()
    if len(cleaned) == 10 and cleaned[4] == "-" and cleaned[7] == "-":
        return f"{cleaned}T23:59:59.999999+00:00" if end_of_day else f"{cleaned}T00:00:00+00:00"
    return cleaned


class DatasetService:
    """Manages SQLite storage of farmer accounts, auth tokens, and interactions."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or settings.sqlite_db_path
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        """Create interactions, farmers, and auth_tokens tables plus safe migrations."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._get_connection()
        try:
            with conn:
                cursor = conn.cursor()
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS farmers (
                        farmer_id TEXT PRIMARY KEY,
                        email TEXT NOT NULL UNIQUE,
                        full_name TEXT NOT NULL,
                        password_hash TEXT NOT NULL,
                        phone TEXT,
                        location TEXT,
                        state TEXT,
                        preferred_crops_json TEXT NOT NULL DEFAULT '[]',
                        farm_size_acres REAL,
                        is_active INTEGER NOT NULL DEFAULT 1,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );
                """)
                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS idx_farmers_email ON farmers(email);
                """)

                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS auth_tokens (
                        token_hash TEXT PRIMARY KEY,
                        farmer_id TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        expires_at TEXT NOT NULL,
                        revoked INTEGER NOT NULL DEFAULT 0,
                        revoked_at TEXT,
                        FOREIGN KEY (farmer_id) REFERENCES farmers(farmer_id) ON DELETE CASCADE
                    );
                """)
                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS idx_auth_tokens_farmer ON auth_tokens(farmer_id);
                """)
                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS idx_auth_tokens_expires ON auth_tokens(expires_at);
                """)

                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS farmer_interactions (
                        interaction_id TEXT PRIMARY KEY,
                        timestamp TEXT NOT NULL,
                        query TEXT NOT NULL,
                        crop TEXT NOT NULL,
                        location TEXT,
                        intent TEXT,
                        crop_stage TEXT,
                        weather_summary TEXT,
                        advisory TEXT NOT NULL,
                        evidence_grounded INTEGER NOT NULL,
                        source_count INTEGER NOT NULL,
                        raw_sources_json TEXT,
                        farmer_id TEXT,
                        weather_policy TEXT,
                        irrigation_decision_json TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                """)

                # Safe migration for pre-existing SQLite databases
                existing_cols = {
                    row["name"]
                    for row in cursor.execute("PRAGMA table_info(farmer_interactions);").fetchall()
                }
                if "farmer_id" not in existing_cols:
                    cursor.execute("ALTER TABLE farmer_interactions ADD COLUMN farmer_id TEXT;")
                if "weather_policy" not in existing_cols:
                    cursor.execute("ALTER TABLE farmer_interactions ADD COLUMN weather_policy TEXT;")
                if "irrigation_decision_json" not in existing_cols:
                    cursor.execute(
                        "ALTER TABLE farmer_interactions ADD COLUMN irrigation_decision_json TEXT;"
                    )

                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS idx_crop ON farmer_interactions(crop);
                """)
                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS idx_timestamp ON farmer_interactions(timestamp);
                """)
                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS idx_intent ON farmer_interactions(intent);
                """)
                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS idx_grounded ON farmer_interactions(evidence_grounded);
                """)
                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS idx_farmer_id ON farmer_interactions(farmer_id);
                """)
        finally:
            conn.close()

    def log_interaction(
        self,
        interaction_id: str,
        timestamp: str,
        query: str,
        crop: str,
        location: Optional[str],
        intent: Optional[str],
        crop_stage: Optional[str],
        weather: Optional[WeatherContext],
        advisory: str,
        evidence_grounded: bool,
        sources: List[SourceReference],
        farmer_id: Optional[str] = None,
        weather_policy: Optional[str] = None,
        irrigation_decision: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Log an advisory or decision-support interaction into the database."""
        weather_summary = None
        if weather and weather.is_available:
            weather_summary = f"{weather.temperature}°C, {weather.humidity}% hum, {weather.condition}"
        elif weather and weather.weather_policy == "skipped_not_relevant":
            weather_summary = "Skipped (not relevant for query intent)"

        resolved_policy = weather_policy or (weather.weather_policy if weather else None)
        raw_sources = json.dumps([s.model_dump() for s in sources], ensure_ascii=False)
        raw_decision = (
            json.dumps(irrigation_decision, ensure_ascii=False)
            if irrigation_decision is not None
            else None
        )

        conn = self._get_connection()
        try:
            with conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT OR REPLACE INTO farmer_interactions (
                        interaction_id, timestamp, query, crop, location,
                        intent, crop_stage, weather_summary, advisory,
                        evidence_grounded, source_count, raw_sources_json,
                        farmer_id, weather_policy, irrigation_decision_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    interaction_id,
                    timestamp,
                    query,
                    crop,
                    location,
                    intent,
                    crop_stage,
                    weather_summary,
                    advisory,
                    1 if evidence_grounded else 0,
                    len(sources),
                    raw_sources,
                    farmer_id,
                    resolved_policy,
                    raw_decision,
                ))
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Internal helper: parameterized filter builder
    # ------------------------------------------------------------------

    def _build_filter_query(
        self,
        crop: Optional[str],
        intent: Optional[str],
        evidence_grounded: Optional[bool],
        farmer_id: Optional[str] = None,
        only_public: bool = False,
        search: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> tuple:
        """
        Return (where_clause, params) for the given optional filters.
        All user-supplied values are bound via SQLite parameters — no string
        interpolation of external data ever occurs.
        """
        conditions: List[str] = []
        params: List[Any] = []

        if farmer_id is not None:
            conditions.append("farmer_id = ?")
            params.append(farmer_id)
        elif only_public:
            conditions.append("farmer_id IS NULL")

        if crop is not None and crop.strip():
            conditions.append("LOWER(crop) = LOWER(?)")
            params.append(crop.strip())
        if intent is not None and intent.strip():
            conditions.append("LOWER(intent) = LOWER(?)")
            params.append(intent.strip())
        if evidence_grounded is not None:
            conditions.append("evidence_grounded = ?")
            params.append(1 if evidence_grounded else 0)
        if search is not None and search.strip():
            like_term = f"%{search.strip()}%"
            conditions.append(
                "(LOWER(query) LIKE LOWER(?) OR LOWER(advisory) LIKE LOWER(?) OR LOWER(COALESCE(location, '')) LIKE LOWER(?))"
            )
            params.extend([like_term, like_term, like_term])
        norm_from = _normalize_date_bound(date_from, end_of_day=False)
        if norm_from:
            conditions.append("timestamp >= ?")
            params.append(norm_from)
        norm_to = _normalize_date_bound(date_to, end_of_day=True)
        if norm_to:
            conditions.append("timestamp <= ?")
            params.append(norm_to)

        where_clause = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        return where_clause, params

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> InteractionRecord:
        return InteractionRecord(
            interaction_id=row["interaction_id"],
            timestamp=row["timestamp"],
            query=row["query"],
            crop=row["crop"],
            location=row["location"],
            intent=row["intent"],
            crop_stage=row["crop_stage"],
            weather_summary=row["weather_summary"],
            weather_policy=row["weather_policy"],
            irrigation_decision=_safe_parse_json_dict(row["irrigation_decision_json"]),
            advisory=row["advisory"],
            evidence_grounded=bool(row["evidence_grounded"]),
            source_count=row["source_count"],
            citations=_safe_parse_sources(row["raw_sources_json"]),
        )

    # ------------------------------------------------------------------
    # Public read API
    # ------------------------------------------------------------------

    def list_interactions(
        self,
        limit: int = 50,
        offset: int = 0,
        crop: Optional[str] = None,
        intent: Optional[str] = None,
        evidence_grounded: Optional[bool] = None,
        farmer_id: Optional[str] = None,
        only_public: bool = False,
        search: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[InteractionRecord]:
        """
        Fetch logged interactions with optional filters and stable pagination.

        Ordering: newest timestamp first, interaction_id ascending as tie-breaker
        for determinism. Limit is capped at _MAX_PAGE_SIZE.
        """
        limit = min(max(limit, 1), _MAX_PAGE_SIZE)
        offset = max(offset, 0)

        where_clause, params = self._build_filter_query(
            crop=crop,
            intent=intent,
            evidence_grounded=evidence_grounded,
            farmer_id=farmer_id,
            only_public=only_public,
            search=search,
            date_from=date_from,
            date_to=date_to,
        )

        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(f"""
                SELECT interaction_id, timestamp, query, crop, location,
                       intent, crop_stage, weather_summary, weather_policy,
                       irrigation_decision_json, advisory,
                       evidence_grounded, source_count, raw_sources_json
                FROM farmer_interactions
                {where_clause}
                ORDER BY timestamp DESC, interaction_id ASC
                LIMIT ? OFFSET ?
            """, (*params, limit, offset))
            rows = cursor.fetchall()
            return [self._row_to_record(row) for row in rows]
        finally:
            conn.close()

    def count_interactions(
        self,
        crop: Optional[str] = None,
        intent: Optional[str] = None,
        evidence_grounded: Optional[bool] = None,
        farmer_id: Optional[str] = None,
        only_public: bool = False,
        search: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> int:
        """Return total logged interactions matching the optional filters."""
        where_clause, params = self._build_filter_query(
            crop=crop,
            intent=intent,
            evidence_grounded=evidence_grounded,
            farmer_id=farmer_id,
            only_public=only_public,
            search=search,
            date_from=date_from,
            date_to=date_to,
        )
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                f"SELECT COUNT(*) FROM farmer_interactions {where_clause}",
                params,
            )
            return cursor.fetchone()[0]
        finally:
            conn.close()

    def get_interaction_for_farmer(
        self,
        interaction_id: str,
        farmer_id: str,
    ) -> Optional[InteractionRecord]:
        """Fetch a single interaction strictly scoped to its owning farmer."""
        conn = self._get_connection()
        try:
            row = conn.execute(
                """
                SELECT interaction_id, timestamp, query, crop, location,
                       intent, crop_stage, weather_summary, weather_policy,
                       irrigation_decision_json, advisory,
                       evidence_grounded, source_count, raw_sources_json
                FROM farmer_interactions
                WHERE interaction_id = ? AND farmer_id = ?
                """,
                (interaction_id, farmer_id),
            ).fetchone()
            return self._row_to_record(row) if row else None
        finally:
            conn.close()

    def delete_interaction_for_farmer(
        self,
        interaction_id: str,
        farmer_id: str,
    ) -> bool:
        """Delete a single interaction strictly scoped to its owning farmer."""
        conn = self._get_connection()
        try:
            with conn:
                cursor = conn.execute(
                    "DELETE FROM farmer_interactions WHERE interaction_id = ? AND farmer_id = ?",
                    (interaction_id, farmer_id),
                )
                return cursor.rowcount > 0
        finally:
            conn.close()

    def get_farmer_stats(self, farmer_id: str) -> Dict[str, Any]:
        """Compute dashboard aggregate statistics strictly scoped to one farmer."""
        conn = self._get_connection()
        try:
            totals_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN evidence_grounded = 1 THEN 1 ELSE 0 END) AS grounded,
                    SUM(CASE WHEN irrigation_decision_json IS NOT NULL THEN 1 ELSE 0 END) AS irrigation_count,
                    MAX(timestamp) AS last_ts
                FROM farmer_interactions
                WHERE farmer_id = ?
                """,
                (farmer_id,),
            ).fetchone()
            crop_rows = conn.execute(
                """
                SELECT LOWER(crop) AS crop_name, COUNT(*) AS cnt
                FROM farmer_interactions
                WHERE farmer_id = ?
                GROUP BY LOWER(crop)
                ORDER BY cnt DESC, crop_name ASC
                """,
                (farmer_id,),
            ).fetchall()
            intent_rows = conn.execute(
                """
                SELECT LOWER(COALESCE(intent, 'general')) AS intent_name, COUNT(*) AS cnt
                FROM farmer_interactions
                WHERE farmer_id = ?
                GROUP BY LOWER(COALESCE(intent, 'general'))
                ORDER BY cnt DESC, intent_name ASC
                """,
                (farmer_id,),
            ).fetchall()
            return {
                "total_interactions": totals_row["total"] or 0,
                "grounded_interactions": totals_row["grounded"] or 0,
                "irrigation_decisions_count": totals_row["irrigation_count"] or 0,
                "last_interaction_at": totals_row["last_ts"],
                "crops_queried": {r["crop_name"]: r["cnt"] for r in crop_rows},
                "intents_queried": {r["intent_name"]: r["cnt"] for r in intent_rows},
            }
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Export helpers — no page-size cap, read-only, never mutate records
    # ------------------------------------------------------------------

    def export_jsonl(
        self,
        crop: Optional[str] = None,
        intent: Optional[str] = None,
        evidence_grounded: Optional[bool] = None,
        farmer_id: Optional[str] = None,
        only_public: bool = False,
    ) -> str:
        """
        Return all matching interactions as a JSON Lines string.
        Each line is a self-contained JSON object with all dataset fields.
        Citations are embedded as a JSON array per record.
        Returns an empty string when no records match.
        """
        where_clause, params = self._build_filter_query(
            crop=crop,
            intent=intent,
            evidence_grounded=evidence_grounded,
            farmer_id=farmer_id,
            only_public=only_public,
        )
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(f"""
                SELECT interaction_id, timestamp, query, crop, location,
                       intent, crop_stage, weather_summary, advisory,
                       evidence_grounded, source_count, raw_sources_json
                FROM farmer_interactions
                {where_clause}
                ORDER BY timestamp DESC, interaction_id ASC
            """, params)
            rows = cursor.fetchall()
        finally:
            conn.close()

        lines: List[str] = []
        for row in rows:
            record = {
                "interaction_id": row["interaction_id"],
                "timestamp": row["timestamp"],
                "query": row["query"],
                "crop": row["crop"],
                "location": row["location"],
                "intent": row["intent"],
                "crop_stage": row["crop_stage"],
                "weather_summary": row["weather_summary"],
                "advisory": row["advisory"],
                "evidence_grounded": bool(row["evidence_grounded"]),
                "source_count": row["source_count"],
                "citations": _safe_parse_sources(row["raw_sources_json"]),
            }
            lines.append(json.dumps(record, ensure_ascii=False))
        return "\n".join(lines)

    def export_csv(
        self,
        crop: Optional[str] = None,
        intent: Optional[str] = None,
        evidence_grounded: Optional[bool] = None,
        farmer_id: Optional[str] = None,
        only_public: bool = False,
    ) -> str:
        """
        Return all matching interactions as a CSV string with a stable header.
        Multi-line advisory text and JSON citations are safely escaped by the
        csv module (QUOTE_ALL). Returns a header-only CSV when no records match.
        """
        where_clause, params = self._build_filter_query(
            crop=crop,
            intent=intent,
            evidence_grounded=evidence_grounded,
            farmer_id=farmer_id,
            only_public=only_public,
        )
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(f"""
                SELECT interaction_id, timestamp, query, crop, location,
                       intent, crop_stage, weather_summary, advisory,
                       evidence_grounded, source_count, raw_sources_json
                FROM farmer_interactions
                {where_clause}
                ORDER BY timestamp DESC, interaction_id ASC
            """, params)
            rows = cursor.fetchall()
        finally:
            conn.close()

        output = io.StringIO()
        writer = csv.writer(output, quoting=csv.QUOTE_ALL, lineterminator="\n")

        # Stable header — never reorder these without a schema-version bump
        writer.writerow([
            "interaction_id",
            "timestamp",
            "query",
            "crop",
            "location",
            "intent",
            "crop_stage",
            "weather_summary",
            "advisory",
            "evidence_grounded",
            "source_count",
            "citations_json",
        ])

        for row in rows:
            citations = _safe_parse_sources(row["raw_sources_json"])
            writer.writerow([
                row["interaction_id"],
                row["timestamp"],
                row["query"],
                row["crop"],
                row["location"] or "",
                row["intent"] or "",
                row["crop_stage"] or "",
                row["weather_summary"] or "",
                row["advisory"],
                "true" if row["evidence_grounded"] else "false",
                row["source_count"],
                json.dumps(citations, ensure_ascii=False),
            ])

        return output.getvalue()


# Global instance
dataset_service = DatasetService()
