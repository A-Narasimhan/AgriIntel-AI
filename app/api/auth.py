"""
Authentication and farmer account API routes plus FastAPI auth dependencies.
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.schemas import (
    AuthResponse,
    ChangePasswordRequest,
    FarmerLoginRequest,
    FarmerProfile,
    FarmerProfileUpdateRequest,
    FarmerRegisterRequest,
    LogoutResponse,
)
from app.services.auth_service import AuthError, auth_service

router = APIRouter(prefix="/auth", tags=["Farmer Authentication"])

_bearer_scheme = HTTPBearer(auto_error=False)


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
def register_farmer(payload: FarmerRegisterRequest) -> AuthResponse:
    """Register a new farmer account and return an authentication token."""
    try:
        return auth_service.register(payload)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)


@router.post("/login", response_model=AuthResponse)
def login_farmer(payload: FarmerLoginRequest) -> AuthResponse:
    """Authenticate an existing farmer and issue a new bearer token."""
    try:
        return auth_service.login(payload.email, payload.password)
    except AuthError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.message,
            headers={"WWW-Authenticate": "Bearer"},
        )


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
