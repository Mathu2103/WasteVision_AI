from typing import List
from fastapi import APIRouter, HTTPException, Path, Query, status

from app.db.database import get_predictions, get_prediction_by_id, delete_prediction
from app.schemas.history import PredictionRecord, DeleteRecordResponse

router = APIRouter(prefix="/history", tags=["Prediction History"])


@router.get(
    "",
    response_model=List[PredictionRecord],
    summary="Get Prediction History",
    description="Returns recent waste classification records ordered by newest first. "
                "Bounded by the limit parameter (default 20, max 100). "
                "Note: History is shared for this local deployment and requires authentication if deployed publicly.",
)
def fetch_history(
    limit: int = Query(
        default=20,
        ge=1,
        le=100,
        description="Maximum number of historical prediction records to retrieve (1-100)",
    )
):
    """Retrieves recent classification records from the local SQLite database."""
    try:
        records = get_predictions(limit=limit)
        return records
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Database query error while retrieving history: {str(e)}",
        )


@router.delete(
    "/{id}",
    response_model=DeleteRecordResponse,
    summary="Delete Prediction Record",
    description="Permanently removes a prediction history record by its unique database ID.",
)
def remove_history_record(
    id: int = Path(..., ge=1, description="Database ID of the record to delete")
):
    """Deletes a specific classification record from SQLite history."""
    try:
        # Check if record exists
        record = get_prediction_by_id(id)
        if not record:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Prediction record with ID {id} not found.",
            )

        deleted = delete_prediction(id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Prediction record with ID {id} could not be deleted.",
            )

        return DeleteRecordResponse(
            id=id,
            message="Prediction record deleted successfully.",
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Database error while deleting record {id}: {str(e)}",
        )
