
import pytest

from backend import history


@pytest.fixture
def test_database(tmp_path, monkeypatch):
    test_db = tmp_path / "history.db"

    monkeypatch.setattr(history, "DB_PATH", test_db)

    history.create_table()

    return test_db


def test_create_table(test_database):
    assert test_database.exists()


def test_save_prediction(test_database):
    history.save_prediction(
        "test.jpg",
        "golden retriever",
        85.5,
        20.5
    )

    data = history.get_history()

    assert len(data) == 1
    assert data[0][1] == "test.jpg"
    assert data[0][2] == "golden retriever"
    assert data[0][3] == 85.5
    assert data[0][4] == 20.5
    assert data[0][5] is not None


def test_get_stats(test_database):
    history.save_prediction("dog.jpg", "dog", 80.0, 20.0)
    history.save_prediction("flower.jpg", "flower", 60.0, 15.0)

    stats = history.get_stats()

    assert stats["total_predictions"] == 2
    assert stats["average_confidence"] == 70.0
    assert stats["classes_detected"] == 2
