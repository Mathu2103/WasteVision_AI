from pathlib import Path
from fastapi import APIRouter, File, UploadFile, HTTPException, status
from app.schemas.prediction import PredictionResponse, ModelStatusResponse
from app.services.inference import (
    inference_service,
    ImageValidationError,
    ModelNotReadyError,
)
from app.db.database import save_prediction

router = APIRouter(tags=["Waste Classification"])


@router.get(
    "/model/status",
    response_model=ModelStatusResponse,
    summary="Check AI Model Status",
    description="Returns whether the trained PyTorch WasteCNN model is loaded in memory and ready for inference.",
)
def get_model_status():
    """Returns AI model readiness and hardware accelerator diagnostics."""
    return inference_service.get_status()


@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Classify Waste Image",
    description="Upload a waste item image (JPEG, PNG, WebP) to receive predicted category and probability breakdown.",
)
async def predict_waste(
    file: UploadFile = File(..., description="Waste image file (JPEG, PNG, or WebP, max 5 MB)")
):
    """
    Classifies an uploaded waste image using the trained WasteCNN PyTorch model,
    and automatically persists the prediction metadata to the SQLite history database.
    """
    # 1. Check if model is initialized and ready
    if not inference_service.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "Model Unavailable",
                "message": inference_service.load_error or "AI Model is not loaded or ready for inference",
            },
        )

    # 2. Read file contents into memory
    try:
        file_bytes = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded file: {str(e)}",
        )

    # 3. Preprocess and run inference
    try:
        prediction_result = inference_service.predict(file_bytes)

        # 4. Save prediction record to SQLite history (only on successful inference)
        try:
            clean_filename = Path(file.filename or "uploaded_image.jpg").name
            record_id = save_prediction(
                filename=clean_filename,
                predicted_class=prediction_result["predicted_class"],
                confidence=prediction_result["confidence"],
                probabilities=prediction_result["probabilities"],
            )
            prediction_result["id"] = record_id
        except Exception as db_err:
            print(f"[Warning] Failed to persist prediction record to SQLite: {db_err}")
            prediction_result["id"] = None

        return prediction_result
    except ImageValidationError as e:
        raise HTTPException(
            status_code=e.status_code,
            detail={"error": "Invalid Image", "message": e.message},
        )
    except ModelNotReadyError as e:
        raise HTTPException(
            status_code=e.status_code,
            detail={"error": "Model Not Ready", "message": e.message},
        )
    except Exception as e:
        # Catch-all safe error reporting (never leak internal tracebacks)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "Inference Error",
                "message": "An unexpected error occurred during image classification.",
            },
        )
    finally:
        await file.close()
