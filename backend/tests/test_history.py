import io
import pytest
from PIL import Image
from fastapi.testclient import TestClient

from app.main import app
from app.db.database import init_db, get_predictions
from app.services.inference import inference_service

client = TestClient(app)


@pytest.fixture(autouse=True)
def setup_test_environment():
    """Ensures database and model weights are initialized."""
    init_db()
    if not inference_service.is_ready:
        inference_service.load_model()
    yield


def create_sample_image_bytes(format="JPEG", size=(100, 100), color=(50, 150, 250)) -> bytes:
    """Generates an in-memory test image."""
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format=format)
    return buf.getvalue()


def test_database_initialization():
    """Verify that init_db creates table without error."""
    init_db()
    records = get_predictions(limit=1)
    assert isinstance(records, list)


def test_successful_prediction_auto_saves_to_history():
    """Verify that POST /api/predict creates a record in SQLite."""
    image_bytes = create_sample_image_bytes(format="JPEG")
    files = {"file": ("autosave_test_bottle.jpg", image_bytes, "image/jpeg")}

    res = client.post("/api/predict", files=files)
    assert res.status_code == 200
    pred_data = res.json()
    assert pred_data["predicted_class"] in inference_service.classes

    # Verify record was stored in history
    history_res = client.get("/api/history?limit=5")
    assert history_res.status_code == 200
    records = history_res.json()
    assert len(records) > 0

    latest = records[0]
    assert latest["filename"] == "autosave_test_bottle.jpg"
    assert latest["predicted_class"] == pred_data["predicted_class"]
    assert pytest.approx(latest["confidence"], abs=0.001) == pred_data["confidence"]
    assert isinstance(latest["id"], int)
    assert "created_at" in latest


def test_failed_prediction_does_not_save_to_history():
    """Verify that invalid/corrupt uploads do NOT generate history records."""
    history_before = client.get("/api/history?limit=100").json()
    count_before = len(history_before)

    # Dispatch corrupted image
    corrupt_bytes = b"NOT_A_VALID_IMAGE_DATA_12345"
    files = {"file": ("fake.jpg", corrupt_bytes, "image/jpeg")}
    res = client.post("/api/predict", files=files)
    assert res.status_code == 400

    history_after = client.get("/api/history?limit=100").json()
    count_after = len(history_after)
    assert count_after == count_before, "Corrupted upload must not create database records"


def test_get_history_limit_parameter():
    """Verify that limit parameter is respected and bounded."""
    # Seed 3 records
    for i in range(3):
        img_bytes = create_sample_image_bytes(format="PNG", color=(i * 30, 100, 100))
        client.post("/api/predict", files={"file": (f"limit_test_{i}.png", img_bytes, "image/png")})

    res_limit_1 = client.get("/api/history?limit=1")
    assert res_limit_1.status_code == 200
    assert len(res_limit_1.json()) == 1

    res_limit_2 = client.get("/api/history?limit=2")
    assert res_limit_2.status_code == 200
    assert len(res_limit_2.json()) == 2


def test_delete_history_record_success():
    """Verify DELETE /api/history/{id} removes the record."""
    # Create record
    img_bytes = create_sample_image_bytes(format="JPEG")
    client.post("/api/predict", files={"file": ("to_delete.jpg", img_bytes, "image/jpeg")})

    history = client.get("/api/history?limit=1").json()
    record_id = history[0]["id"]

    del_res = client.delete(f"/api/history/{record_id}")
    assert del_res.status_code == 200
    assert del_res.json()["id"] == record_id

    # Confirm record is gone
    refreshed_history = client.get("/api/history?limit=100").json()
    ids = [r["id"] for r in refreshed_history]
    assert record_id not in ids


def test_delete_history_record_not_found():
    """Verify DELETE /api/history/{id} returns 404 for invalid ID."""
    del_res = client.delete("/api/history/9999999")
    assert del_res.status_code == 404
    assert "not found" in del_res.json()["detail"].lower()
