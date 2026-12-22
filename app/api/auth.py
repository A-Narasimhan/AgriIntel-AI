"""
Authentication and farmer account API routes plus FastAPI auth dependencies.
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import settings
from app.core.schemas import (
    AuthResponse,
    ChangePasswordRequest,
    FarmerLoginRequest,
    FarmerProfile,
    FarmerProfileUpdateRequest,
    FarmerRegisterRequest,
    LogoutResponse,
)
from app.services.auth_rate_limiter import auth_rate_limiter
from app.services.auth_service import AuthError, auth_service

router = APIRouter(prefix="/auth", tags=["Farmer Authentication"])

_bearer_scheme = HTTPBearer(auto_error=False)


def _client_key(request: Request) -> str:
    """Resolve a stable client identifier for rate limiting."""
    client_host = request.client.host if request.client and request.client.host else "unknown"
    return client_host


def _enforce_rate_limit(
    key: str,
    max_attempts: int,
    window_seconds: int,
    cooldown_seconds: int,
    action: str,
) -> None:
    allowed, retry_after = auth_rate_limiter.check(
        key=key,
        max_attempts=max_attempts,
        window_seconds=window_seconds,
        cooldown_seconds=cooldown_seconds,
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Too many {action} attempts. Please try again in {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )


def get_current_farmer(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
) -> FarmerProfile:
    """Require a valid, non-expired, non-revoked bearer token."""
    if not credentials or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Provide a valid Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        return auth_service.authenticate_token(credentials.credentials)
    except AuthError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.message,
            headers={"WWW-Authenticate": "Bearer"},
        )


def get_optional_farmer(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
) -> Optional[FarmerProfile]:
    """
    Allow anonymous requests while strictly rejecting invalid tokens if provided.
    Used by shared endpoints (e.g., POST /advisory, POST /decision-support/irrigation)
    so logged-in farmers have interactions stored privately under their account.
    """
    if credentials is None:
        return None
    if credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise HTTPException(
            status_code=401,
            detail="Malformed Authorization header. Use 'Bearer <token>'.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        return auth_service.authenticate_token(credentials.credentials)
    except AuthError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.message,
            headers={"WWW-Authenticate": "Bearer"},
        )


def get_raw_bearer_token(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
) -> str:
    if not credentials or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise HTTPException(
            status_code=401,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return credentials.credentials


@router.post("/register", response_model=AuthResponse, status_code=201)
def register_farmer(payload: FarmerRegisterRequest, request: Request) -> AuthResponse:
    """Register a new farmer account and return an authentication token."""
    _enforce_rate_limit(
        key=f"register:{_client_key(request)}",
        max_attempts=settings.auth_register_max_attempts,
        window_seconds=settings.auth_rate_limit_window_seconds,
        cooldown_seconds=settings.auth_register_cooldown_seconds,
        action="registration",
    )
    try:
        return auth_service.register(payload)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)


@router.post("/login", response_model=AuthResponse)
def login_farmer(payload: FarmerLoginRequest, request: Request) -> AuthResponse:
    """Authenticate an existing farmer and issue a new bearer token."""
    email_key = (payload.email or "").strip().lower()
    rate_key = f"login:{_client_key(request)}:{email_key}"

    blocked, retry_after = auth_rate_limiter.is_blocked(rate_key)
    if blocked:
        raise HTTPException(
            status_code=429,
            detail=f"Too many login attempts. Please try again in {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )

    try:
        response = auth_service.login(payload.email, payload.password)
    except AuthError as exc:
        if exc.status_code == 401:
            allowed, retry_after = auth_rate_limiter.record(
                key=rate_key,
                max_attempts=settings.auth_login_max_attempts,
                window_seconds=settings.auth_rate_limit_window_seconds,
                cooldown_seconds=settings.auth_login_cooldown_seconds,
            )
            if not allowed:
                raise HTTPException(
                    status_code=429,
                    detail=f"Too many login attempts. Please try again in {retry_after} seconds.",
                    headers={"Retry-After": str(retry_after)},
                )
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.message,
            headers={"WWW-Authenticate": "Bearer"},
        )

    auth_rate_limiter.clear_key(rate_key)
    return response


@router.post("/logout", response_model=LogoutResponse)
def logout_farmer(
    current_farmer: FarmerProfile = Depends(get_current_farmer),
    raw_token: str = Depends(get_raw_bearer_token),
) -> LogoutResponse:
    """Revoke the active bearer token."""
    auth_service.logout(raw_token)
    return LogoutResponse(
        status="logged_out",
        message=f"Signed out {current_farmer.email}. Active token has been revoked.",
    )


@router.get("/me", response_model=FarmerProfile)
def get_authenticated_farmer(
    current_farmer: FarmerProfile = Depends(get_current_farmer),
) -> FarmerProfile:
    """Return the authenticated farmer's safe profile."""
    return current_farmer
