import io
import json
from pathlib import Path
import pytest
from PIL import Image
from fastapi.testclient import TestClient

from app.main import app
from app.services.inference import inference_service

# Client with lifespan context manager triggered
client = TestClient(app)


@pytest.fixture(autouse=True)
def ensure_model_loaded():
    """Ensures inference_service has loaded model weights before tests."""
    if not inference_service.is_ready:
        inference_service.load_model()
    yield


def create_test_image(format="JPEG", size=(100, 100), color=(0, 200, 100)) -> bytes:
    """Helper to generate a valid in-memory image for testing."""
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format=format)
    return buf.getvalue()


# -------------------------------------------------------------
# 1. Existing Health Endpoint Check
# -------------------------------------------------------------
def test_health_check_operational():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# -------------------------------------------------------------
# 2. Model Status Endpoint
# -------------------------------------------------------------
def test_model_status_endpoint():
    response = client.get("/api/model/status")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ready"
    assert data["model_name"] in ["WasteCNN", "MobileNetV2"]
    assert data["num_classes"] == 6
    assert data["checkpoint_loaded"] is True
    assert set(data["classes"]) == {"cardboard", "glass", "metal", "paper", "plastic", "trash"}


# -------------------------------------------------------------
# 3. Valid Synthetic Image Prediction (FastAPI endpoint test)
# -------------------------------------------------------------
def test_predict_valid_image():
    image_bytes = create_test_image(format="JPEG")
    files = {"file": ("test_waste.jpg", image_bytes, "image/jpeg")}
    response = client.post("/api/predict", files=files)

    assert response.status_code == 200
    data = response.json()
    assert "predicted_class" in data
    assert data["predicted_class"] in inference_service.classes
    assert 0.0 <= data["confidence"] <= 1.0
    assert len(data["probabilities"]) == 6

    # Verify probabilities sum to approximately 1.0
    prob_sum = sum(data["probabilities"].values())
    assert pytest.approx(prob_sum, abs=0.01) == 1.0


# -------------------------------------------------------------
# 4. Unsupported File Type
# -------------------------------------------------------------
def test_predict_unsupported_file_type():
    text_content = b"This is a text file, not a waste image."
    files = {"file": ("document.txt", text_content, "text/plain")}
    response = client.post("/api/predict", files=files)

    assert response.status_code == 400
    detail = response.json().get("detail", {})
    assert "Invalid Image" in str(detail) or "Unsupported image format" in str(detail)


# -------------------------------------------------------------
# 5. Corrupted Image File
# -------------------------------------------------------------
def test_predict_corrupted_image():
    corrupted_bytes = b"\xFF\xD8\xFF\xE0\x00\x10JFIF\x00\x01\x01--RANDOM_GARBAGE--"
    files = {"file": ("corrupt.jpg", corrupted_bytes, "image/jpeg")}
    response = client.post("/api/predict", files=files)

    assert response.status_code == 400
    detail = response.json().get("detail", {})
    assert "Invalid Image" in str(detail) or "corrupted" in str(detail).lower()


# -------------------------------------------------------------
# 6. Empty Upload
# -------------------------------------------------------------
def test_predict_empty_upload():
    empty_bytes = b""
    files = {"file": ("empty.png", empty_bytes, "image/png")}
    response = client.post("/api/predict", files=files)

    assert response.status_code == 400
    assert "empty" in str(response.json()).lower()


# -------------------------------------------------------------
# 7. Image Exceeding 5 MB Limit
# -------------------------------------------------------------
def test_predict_oversized_image():
    # 5.5 MB payload
    large_payload = b"0" * (5 * 1024 * 1024 + 500 * 1024)
    files = {"file": ("huge_photo.jpg", large_payload, "image/jpeg")}
    response = client.post("/api/predict", files=files)

    assert response.status_code == 413
    assert "5 MB" in str(response.json())


# -------------------------------------------------------------
# 8. Missing Model Checkpoint / 503 Service Unavailable
# -------------------------------------------------------------
def test_predict_model_unavailable_returns_503():
    # Temporarily simulate unready model state
    original_state = inference_service.is_ready
    original_error = inference_service.load_error
    try:
        inference_service.is_ready = False
        inference_service.load_error = "Checkpoint not loaded for testing"

        image_bytes = create_test_image()
        files = {"file": ("sample.jpg", image_bytes, "image/jpeg")}
        response = client.post("/api/predict", files=files)

        assert response.status_code == 503
        data = response.json()
        assert "Model Unavailable" in str(data)
    finally:
        # Restore service state
        inference_service.is_ready = original_state
        inference_service.load_error = original_error


# -------------------------------------------------------------
# 9. Prediction Response Schema Validation
# -------------------------------------------------------------
def test_prediction_schema_and_class_mapping():
    image_bytes = create_test_image(format="PNG")
    files = {"file": ("cardboard_test.png", image_bytes, "image/png")}
    response = client.post("/api/predict", files=files)

    assert response.status_code == 200
    data = response.json()
    assert isinstance(data["predicted_class"], str)
    assert isinstance(data["confidence"], float)
    assert isinstance(data["probabilities"], dict)

    expected_classes = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
    for cls_name in expected_classes:
        assert cls_name in data["probabilities"]
        assert 0.0 <= data["probabilities"][cls_name] <= 1.0


# -------------------------------------------------------------
# 10. REAL INTEGRATION TEST: Actual Held-Out Test Image
# -------------------------------------------------------------
def test_real_inference_with_held_out_dataset_image():
    """
    Real Integration Test:
    Reads an actual raw image from the held-out test split,
    dispatches it to POST /api/predict, and verifies genuine model inference.
    """
    manifest_path = Path("ml/data/splits/splits.json")
    if not manifest_path.exists():
        manifest_path = Path("..") / manifest_path

    assert manifest_path.exists(), "Splits manifest must exist for integration test"

    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    test_files = manifest["full"]["test"]["files"]
    test_labels = manifest["full"]["test"]["labels"]
    assert len(test_files) > 0, "Test set must contain files"

    # Pick the first real test image
    test_img_path = Path(test_files[0])
    if not test_img_path.exists():
        test_img_path = Path("..") / test_img_path

    assert test_img_path.exists(), f"Real image file must exist: {test_img_path}"
    true_label_idx = test_labels[0]
    expected_true_class = inference_service.idx_to_class[true_label_idx]

    with open(test_img_path, "rb") as f:
        real_image_bytes = f.read()

    files = {"file": (test_img_path.name, real_image_bytes, "image/jpeg")}
    response = client.post("/api/predict", files=files)

    assert response.status_code == 200, f"Predict failed: {response.text}"
    result = response.json()

    print(f"\n[Real Integration Test Result]")
    print(f"  Image File:       {test_img_path.name}")
    print(f"  Ground Truth:     {expected_true_class}")
    print(f"  Model Prediction: {result['predicted_class']}")
    print(f"  Confidence:       {result['confidence'] * 100:.2f}%")
    print(f"  Probabilities:    {result['probabilities']}")

    assert result["predicted_class"] in inference_service.classes
    assert result["confidence"] > 0.0
    assert result["probabilities"][result["predicted_class"]] == result["confidence"]
