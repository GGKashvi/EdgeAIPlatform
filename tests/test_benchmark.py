
from io import BytesIO

import pytest
from PIL import Image

from backend import app as app_module


@pytest.fixture
def client():
    app_module.app.config.update(TESTING=True)

    with app_module.app.test_client() as client:
        yield client


def test_benchmark_without_image(client):
    response = client.post("/benchmark", data={})

    assert response.status_code == 400


def test_benchmark_rejects_unsupported_file(client):
    response = client.post(
        "/benchmark",
        data={
            "image": (BytesIO(b"fake file"), "document.pdf")
        },
        content_type="multipart/form-data"
    )

    assert response.status_code == 400


def test_benchmark_rejects_fake_image(client):
    response = client.post(
        "/benchmark",
        data={
            "image": (BytesIO(b"not an image"), "fake.jpg")
        },
        content_type="multipart/form-data"
    )

    assert response.status_code == 400


def test_benchmark_success(client, monkeypatch):
    sample_result = {
        "pytorch_time": 50.0,
        "executorch_time": 15.0,
        "speedup": 3.33,
        "predictions_match": True
    }

    # Mock the actual benchmark function
    monkeypatch.setattr(
        app_module,
        "benchmark",
        lambda image: sample_result
    )

    # Create a valid PNG image
    image = Image.new("RGB", (100, 100), color="red")

    image_bytes = BytesIO()
    image.save(image_bytes, format="PNG")
    image_bytes.seek(0)

    response = client.post(
        "/benchmark",
        data={
            "image": (image_bytes, "test.png")
        },
        content_type="multipart/form-data"
    )

    assert response.status_code == 200

    data = response.get_json()

    assert data["pytorch_time"] == 50.0
    assert data["executorch_time"] == 15.0
    assert data["speedup"] == 3.33
    assert data["predictions_match"] is True

def test_benchmark_handles_internal_error(client, monkeypatch):
    def fail_benchmark(image):
        raise RuntimeError("Simulated benchmark failure")

    monkeypatch.setattr(
        app_module,
        "benchmark",
        fail_benchmark
    )

    # Create a valid PNG image
    image = Image.new("RGB", (100, 100), color="red")

    image_bytes = BytesIO()
    image.save(image_bytes, format="PNG")
    image_bytes.seek(0)

    response = client.post(
        "/benchmark",
        data={
            "image": (image_bytes, "test.png")
        },
        content_type="multipart/form-data"
    )

    assert response.status_code == 500

    data = response.get_json()

    assert data["error"] == "An internal error occurred during benchmarking."



def test_benchmark_rejects_oversized_file(client):
    large_file = BytesIO(b"x" * (11 * 1024 * 1024))

    response = client.post(
        "/benchmark",
        data={
            "image": (large_file, "large.jpg")
        },
        content_type="multipart/form-data"
    )

    assert response.status_code == 413

    data = response.get_json()

    assert data["error"] == "File too large. Maximum upload size is 10 MB."
