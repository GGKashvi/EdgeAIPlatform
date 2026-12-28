
from io import BytesIO

import backend.app as app_module
import pytest


@pytest.fixture
def client():
    app_module.app.config.update(TESTING=True)

    with app_module.app.test_client() as client:
        yield client


def test_home_page(client):
    response = client.get("/")

    assert response.status_code == 200
    assert b"html" in response.data.lower()


def test_history_api(client, monkeypatch):
    sample = [
        (1, "test.jpg", "dog", 85.5, 12.3, "2026-12-18 00:00:00")
    ]

    monkeypatch.setattr(
        app_module, "get_history", lambda: sample
    )

    response = client.get("/history")

    assert response.status_code == 200

    data = response.get_json()

    assert len(data) == 1
    assert data[0]["prediction"] == "dog"
    assert data[0]["inference_time"] == 12.3


def test_stats_api(client, monkeypatch):
    sample = {
        "total_predictions": 2,
        "average_confidence": 70.0,
        "classes_detected": 2
    }

    monkeypatch.setattr(
        app_module, "get_stats", lambda: sample
    )

    response = client.get("/stats")

    assert response.status_code == 200
    assert response.get_json() == sample


def test_predict_without_image(client):
    response = client.post("/predict", data={})

    assert response.status_code == 400


def test_predict_rejects_unsupported_file(client):
    response = client.post(
        "/predict",
        data={
            "image": (BytesIO(b"fake file"), "fake.pdf")
        },
        content_type="multipart/form-data"
    )

    assert response.status_code == 400


def test_predict_rejects_fake_image(client):
    response = client.post(
        "/predict",
        data={
            "image": (BytesIO(b"not an image"), "fake.jpg")
        },
        content_type="multipart/form-data"
    )

    assert response.status_code == 400

def test_predict_handles_internal_error(client, monkeypatch):
    from PIL import Image
    from io import BytesIO

    # Simulate an inference engine failure
    class FakeMethod:
        def execute(self, inputs):
            raise RuntimeError("Simulated model failure")

    monkeypatch.setattr(app_module, "method", FakeMethod())

    # Create a valid PNG image
    image = Image.new("RGB", (100, 100), color="red")

    image_bytes = BytesIO()
    image.save(image_bytes, format="PNG")
    image_bytes.seek(0)

    response = client.post(
        "/predict",
        data={
            "image": (image_bytes, "test.png")
        },
        content_type="multipart/form-data"
    )

    assert response.status_code == 500

    data = response.get_json()

    assert data["error"] == "An internal error occurred during prediction."


def test_predict_rejects_oversized_file(client):
    from io import BytesIO

    large_file = BytesIO(b"x" * (11 * 1024 * 1024))

    response = client.post(
        "/predict",
        data={
            "image": (large_file, "large.jpg")
        },
        content_type="multipart/form-data"
    )

    assert response.status_code == 413

    data = response.get_json()

    assert data["error"] == "File too large. Maximum upload size is 10 MB."
