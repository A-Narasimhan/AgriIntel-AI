"""
Farmer authentication, session token management, and profile service.

Reuses the existing SQLite database managed by DatasetService (`data/interactions.db`)
so there is no duplicate database. Passwords are hashed with PBKDF2-HMAC-SHA256
and opaque bearer tokens are stored strictly as SHA-256 hashes.
"""

import base64
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import re
import secrets
import sqlite3
from typing import List, Optional
import uuid

from app.core.config import settings
from app.core.schemas import (
    AuthResponse,
    FarmerProfile,
    FarmerProfileUpdateRequest,
    FarmerRegisterRequest,
)
from app.rag.metadata import normalize_crop_name
from app.services.dataset_service import dataset_service

_EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class AuthError(Exception):
    """Base authentication/account error with an HTTP-friendly status code."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def hash_password(password: str, iterations: Optional[int] = None) -> str:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256 with a random salt."""
    iters = iterations or settings.pbkdf2_iterations
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iters)
    salt_b64 = base64.b64encode(salt).decode("ascii")
    hash_b64 = base64.b64encode(digest).decode("ascii")
    return f"pbkdf2_sha256${iters}${salt_b64}${hash_b64}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2-HMAC-SHA256 hash."""
    try:
        algorithm, iter_str, salt_b64, hash_b64 = stored_hash.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt = base64.b64decode(salt_b64.encode("ascii"))
        expected = base64.b64decode(hash_b64.encode("ascii"))
    except (ValueError, TypeError):
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual, expected)


def hash_token(token: str) -> str:
    """Hash an opaque bearer token with SHA-256 before database storage/lookup."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _validate_email(email: str) -> str:
    cleaned = (email or "").strip().lower()
    if not _EMAIL_PATTERN.match(cleaned):
        raise AuthError("Please enter a valid email address.", status_code=400)
    return cleaned


def _validate_password(password: str) -> None:
    if len(password or "") < settings.password_min_length:
        raise AuthError(
            f"Password must be at least {settings.password_min_length} characters long.",
            status_code=400,
        )
    if not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        raise AuthError(
            "Password must contain at least one letter and one number.",
            status_code=400,
        )


def _validate_crops(crops: Optional[List[str]]) -> List[str]:
    if not crops:
        return []
    supported = set(settings.supported_crops)
    normalized: List[str] = []
    for raw in crops:
        crop = normalize_crop_name(raw)
        if not crop or crop not in supported:
            raise AuthError(
                f"Unsupported crop '{raw}'. Supported crops: {', '.join(settings.supported_crops)}.",
                status_code=400,
            )
        if crop not in normalized:
            normalized.append(crop)
    return normalized


def _safe_parse_crops(raw_json: Optional[str]) -> List[str]:
    if not raw_json:
        return []
    try:
        parsed = json.loads(raw_json)
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    return []


def _row_to_profile(row: sqlite3.Row) -> FarmerProfile:
    return FarmerProfile(
        farmer_id=row["farmer_id"],
        email=row["email"],
        full_name=row["full_name"],
        phone=row["phone"],
        location=row["location"],
        state=row["state"],
        preferred_crops=_safe_parse_crops(row["preferred_crops_json"]),
        farm_size_acres=row["farm_size_acres"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


class AuthService:
    """Manages farmer accounts, hashed passwords, and revocable bearer tokens."""

    def __init__(self, ds=dataset_service):
        self._ds = ds

    def _conn(self) -> sqlite3.Connection:
        self._ds._init_db()
        return self._ds._get_connection()

    def _issue_token(self, conn: sqlite3.Connection, farmer_id: str) -> tuple[str, str]:
        raw_token = secrets.token_urlsafe(32)
        token_digest = hash_token(raw_token)
        now = _utc_now()
        expires_at = (now + timedelta(hours=settings.auth_token_ttl_hours)).isoformat()
        conn.execute(
            """
            INSERT INTO auth_tokens (token_hash, farmer_id, created_at, expires_at, revoked)
            VALUES (?, ?, ?, ?, 0)
            """,
            (token_digest, farmer_id, now.isoformat(), expires_at),
        )
        return raw_token, expires_at

    def register(self, payload: FarmerRegisterRequest) -> AuthResponse:
        email = _validate_email(payload.email)
        _validate_password(payload.password)
        full_name = payload.full_name.strip()
        if len(full_name) < 2:
            raise AuthError("Full name must be at least 2 characters.", status_code=400)
        crops = _validate_crops(payload.preferred_crops)

        farmer_id = str(uuid.uuid4())
        now_iso = _utc_now().isoformat()
        pw_hash = hash_password(payload.password)

        conn = self._conn()
        try:
            with conn:
                try:
                    conn.execute(
                        """
                        INSERT INTO farmers (
                            farmer_id, email, full_name, password_hash,
                            phone, location, state, preferred_crops_json,
                            farm_size_acres, is_active, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                        """,
                        (
                            farmer_id,
                            email,
                            full_name,
                            pw_hash,
                            payload.phone.strip() if payload.phone else None,
                            payload.location.strip() if payload.location else None,
                            payload.state.strip() if payload.state else None,
                            json.dumps(crops),
                            payload.farm_size_acres,
                            now_iso,
                            now_iso,
                        ),
                    )
                except sqlite3.IntegrityError:
                    raise AuthError(
                        "An account with this email already exists.",
                        status_code=409,
                    )
                token, expires_at = self._issue_token(conn, farmer_id)
                row = conn.execute(
                    "SELECT * FROM farmers WHERE farmer_id = ?",
                    (farmer_id,),
                ).fetchone()
        finally:
            conn.close()

        return AuthResponse(
            access_token=token,
            token_type="bearer",
            expires_at=expires_at,
            farmer=_row_to_profile(row),
        )

    def login(self, email: str, password: str) -> AuthResponse:
        cleaned_email = (email or "").strip().lower()
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT * FROM farmers WHERE email = ? AND is_active = 1",
                (cleaned_email,),
            ).fetchone()
            if not row or not verify_password(password or "", row["password_hash"]):
                raise AuthError("Invalid email or password.", status_code=401)
            with conn:
                token, expires_at = self._issue_token(conn, row["farmer_id"])
        finally:
            conn.close()

        return AuthResponse(
            access_token=token,
            token_type="bearer",
            expires_at=expires_at,
            farmer=_row_to_profile(row),
        )

    def authenticate_token(self, raw_token: str) -> FarmerProfile:
        if not raw_token:
            raise AuthError("Authentication required.", status_code=401)
        digest = hash_token(raw_token)
        now = _utc_now()
        conn = self._conn()
        try:
            row = conn.execute(
                """
                SELECT f.*, t.expires_at, t.revoked
                FROM auth_tokens t
                JOIN farmers f ON f.farmer_id = t.farmer_id
                WHERE t.token_hash = ?
                """,
                (digest,),
            ).fetchone()
            if not row or row["revoked"] or not row["is_active"]:
                raise AuthError("Invalid or revoked authentication token.", status_code=401)
            try:
                expires_at = datetime.fromisoformat(row["expires_at"])
                if expires_at.tzinfo is None:
                    expires_at = expires_at.replace(tzinfo=timezone.utc)
            except (TypeError, ValueError):
                raise AuthError("Invalid authentication token expiry.", status_code=401)
            if expires_at <= now:
                raise AuthError("Authentication token has expired. Please log in again.", status_code=401)
            return _row_to_profile(row)
        finally:
            conn.close()

    def logout(self, raw_token: str) -> None:
        if not raw_token:
            return
        digest = hash_token(raw_token)
        now_iso = _utc_now().isoformat()
        conn = self._conn()
        try:
            with conn:
                conn.execute(
                    """
                    UPDATE auth_tokens
                    SET revoked = 1, revoked_at = ?
                    WHERE token_hash = ? AND revoked = 0
                    """,
                    (now_iso, digest),
                )
        finally:
            conn.close()

    def update_profile(
        self,
        farmer_id: str,
        payload: FarmerProfileUpdateRequest,
    ) -> FarmerProfile:
        updates = {}
        if payload.full_name is not None:
            cleaned = payload.full_name.strip()
            if len(cleaned) < 2:
                raise AuthError("Full name must be at least 2 characters.", status_code=400)
            updates["full_name"] = cleaned
        if payload.phone is not None:
            updates["phone"] = payload.phone.strip() or None
        if payload.location is not None:
            updates["location"] = payload.location.strip() or None
        if payload.state is not None:
            updates["state"] = payload.state.strip() or None
        if payload.preferred_crops is not None:
            updates["preferred_crops_json"] = json.dumps(_validate_crops(payload.preferred_crops))
        if payload.farm_size_acres is not None:
            updates["farm_size_acres"] = payload.farm_size_acres

        now_iso = _utc_now().isoformat()
        conn = self._conn()
        try:
            with conn:
                if updates:
                    updates["updated_at"] = now_iso
                    set_clause = ", ".join(f"{col} = ?" for col in updates)
                    params = list(updates.values()) + [farmer_id]
                    conn.execute(
                        f"UPDATE farmers SET {set_clause} WHERE farmer_id = ? AND is_active = 1",
                        params,
                    )
                row = conn.execute(
                    "SELECT * FROM farmers WHERE farmer_id = ? AND is_active = 1",
                    (farmer_id,),
                ).fetchone()
                if not row:
                    raise AuthError("Farmer account not found.", status_code=404)
                return _row_to_profile(row)
        finally:
            conn.close()

    def change_password(
        self,
        farmer_id: str,
        current_password: str,
        new_password: str,
        keep_token: Optional[str] = None,
    ) -> None:
        _validate_password(new_password)
        now_iso = _utc_now().isoformat()
        new_hash = hash_password(new_password)
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT password_hash FROM farmers WHERE farmer_id = ? AND is_active = 1",
                (farmer_id,),
            ).fetchone()
            if not row or not verify_password(current_password or "", row["password_hash"]):
                raise AuthError("Current password is incorrect.", status_code=400)
            with conn:
                conn.execute(
                    "UPDATE farmers SET password_hash = ?, updated_at = ? WHERE farmer_id = ?",
                    (new_hash, now_iso, farmer_id),
                )
                if keep_token:
                    conn.execute(
                        """
                        UPDATE auth_tokens
                        SET revoked = 1, revoked_at = ?
                        WHERE farmer_id = ? AND token_hash != ? AND revoked = 0
                        """,
                        (now_iso, farmer_id, hash_token(keep_token)),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE auth_tokens
                        SET revoked = 1, revoked_at = ?
                        WHERE farmer_id = ? AND revoked = 0
                        """,
                        (now_iso, farmer_id),
                    )
        finally:
            conn.close()


auth_service = AuthService()
