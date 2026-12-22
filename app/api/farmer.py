"""
Protected farmer profile, dashboard, and private interaction history API routes.

Every endpoint requires a valid Bearer token and strictly scopes queries and
mutations to `current_farmer.farmer_id` so no farmer can access another
farmer's private records.
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.auth import get_current_farmer, get_raw_bearer_token
from app.core.schemas import (
    ChangePasswordRequest,
    FarmerDashboardResponse,
    FarmerDashboardStats,
    FarmerProfile,
    FarmerProfileUpdateRequest,
    InteractionListResponse,
    InteractionRecord,
)
from app.services.auth_service import AuthError, auth_service
from app.services.dataset_service import dataset_service

router = APIRouter(prefix="/farmer", tags=["Farmer Dashboard & Profile"])


@router.get("/profile", response_model=FarmerProfile)
def get_farmer_profile(
    current_farmer: FarmerProfile = Depends(get_current_farmer),
) -> FarmerProfile:
    """Return the signed-in farmer's profile."""
    return current_farmer


@router.put("/profile", response_model=FarmerProfile)
def update_farmer_profile(
    payload: FarmerProfileUpdateRequest,
    current_farmer: FarmerProfile = Depends(get_current_farmer),
) -> FarmerProfile:
    """Update editable fields on the signed-in farmer's profile."""
    try:
        return auth_service.update_profile(current_farmer.farmer_id, payload)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)


@router.post("/change-password")
def change_farmer_password(
    payload: ChangePasswordRequest,
    current_farmer: FarmerProfile = Depends(get_current_farmer),
    raw_token: str = Depends(get_raw_bearer_token),
):
    """Change the signed-in farmer's password and revoke other active sessions."""
    try:
        auth_service.change_password(
            farmer_id=current_farmer.farmer_id,
            current_password=payload.current_password,
            new_password=payload.new_password,
            keep_token=raw_token,
        )
        return {"status": "password_updated", "message": "Password updated successfully. Other sessions were signed out."}
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)


@router.get("/dashboard", response_model=FarmerDashboardResponse)
def get_farmer_dashboard(
    current_farmer: FarmerProfile = Depends(get_current_farmer),
) -> FarmerDashboardResponse:
    """Return the authenticated farmer's dashboard summary and recent history."""
    stats_dict = dataset_service.get_farmer_stats(current_farmer.farmer_id)
    recent_interactions = dataset_service.list_interactions(
        limit=5,
        offset=0,
        farmer_id=current_farmer.farmer_id,
    )
    recent_advisories = [r for r in recent_interactions if r.advisory]
    return FarmerDashboardResponse(
        farmer=current_farmer,
        stats=FarmerDashboardStats(**stats_dict),
        recent_interactions=recent_interactions,
        recent_advisories=recent_advisories,
    )


@router.get("/interactions", response_model=InteractionListResponse)
def list_farmer_interactions(
    limit: int = Query(20, ge=1, le=200, description="Maximum records to return (1–200)."),
    offset: int = Query(0, ge=0, description="Number of records to skip."),
    crop: Optional[str] = Query(None, description="Filter by crop name."),
    intent: Optional[str] = Query(None, description="Filter by detected intent."),
    evidence_grounded: Optional[bool] = Query(None, description="Filter by grounding status."),
    search: Optional[str] = Query(None, max_length=200, description="Search query, advisory, or location."),
    date_from: Optional[str] = Query(None, description="Start date/timestamp (ISO-8601 or YYYY-MM-DD)."),
    date_to: Optional[str] = Query(None, description="End date/timestamp (ISO-8601 or YYYY-MM-DD)."),
    current_farmer: FarmerProfile = Depends(get_current_farmer),
) -> InteractionListResponse:
    """List private query and advisory history for the authenticated farmer."""
    records = dataset_service.list_interactions(
        limit=limit,
        offset=offset,
        crop=crop,
        intent=intent,
        evidence_grounded=evidence_grounded,
        farmer_id=current_farmer.farmer_id,
        search=search,
        date_from=date_from,
        date_to=date_to,
    )
    total = dataset_service.count_interactions(
        crop=crop,
        intent=intent,
        evidence_grounded=evidence_grounded,
        farmer_id=current_farmer.farmer_id,
        search=search,
        date_from=date_from,
        date_to=date_to,
    )
    return InteractionListResponse(
        total=total,
        limit=limit,
        offset=offset,
        interactions=records,
    )


@router.get("/interactions/{interaction_id}", response_model=InteractionRecord)
def get_farmer_interaction(
    interaction_id: str,
    current_farmer: FarmerProfile = Depends(get_current_farmer),
) -> InteractionRecord:
    """Fetch a single private interaction owned by the authenticated farmer."""
    record = dataset_service.get_interaction_for_farmer(
        interaction_id=interaction_id,
        farmer_id=current_farmer.farmer_id,
    )
    if not record:
        raise HTTPException(status_code=404, detail="Interaction record not found.")
    return record


@router.delete("/interactions/{interaction_id}")
def delete_farmer_interaction(
    interaction_id: str,
    current_farmer: FarmerProfile = Depends(get_current_farmer),
):
    """Delete a private interaction owned by the authenticated farmer."""
    deleted = dataset_service.delete_interaction_for_farmer(
        interaction_id=interaction_id,
        farmer_id=current_farmer.farmer_id,
    )
    if not deleted:
        raise HTTPException(status_code=404, detail="Interaction record not found.")
    return {"status": "deleted", "interaction_id": interaction_id}
