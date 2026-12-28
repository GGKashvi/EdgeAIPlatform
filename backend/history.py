
import sqlite3
from pathlib import Path

DB_PATH = Path("database/history.db")


# Connect to database
def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = None

    return conn


# Create database table
def create_table():

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_name TEXT,
                prediction TEXT,
                confidence REAL,
                inference_time REAL,
                timestamp TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Check existing columns
        columns = [
            row[1] for row in conn.execute(
                "PRAGMA table_info(predictions)"
            ).fetchall()
        ]

        # Add missing columns without deleting old records
        if "inference_time" not in columns:
            conn.execute(
                "ALTER TABLE predictions ADD COLUMN inference_time REAL"
            )

        if "timestamp" not in columns:
            conn.execute(
                "ALTER TABLE predictions ADD COLUMN timestamp TEXT"
            )

            conn.execute("""
                UPDATE predictions
                SET timestamp = CURRENT_TIMESTAMP
                WHERE timestamp IS NULL
            """)

        # Index for faster history retrieval
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_predictions_id
            ON predictions(id)
        """)


# Save prediction
def save_prediction(image_name, prediction, confidence, inference_time):

    with get_connection() as conn:

        conn.execute("""
            INSERT INTO predictions
            (image_name, prediction, confidence, inference_time, timestamp)
            VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
        """, (
            image_name,
            prediction,
            confidence,
            inference_time
        ))


# Get prediction history
def get_history():

    with get_connection() as conn:

        data = conn.execute("""
            SELECT
                id,
                image_name,
                prediction,
                confidence,
                inference_time,
                timestamp
            FROM predictions
            ORDER BY id DESC
        """).fetchall()

    return data


# Get dashboard statistics
def get_stats():

    with get_connection() as conn:

        data = conn.execute("""
            SELECT
                COUNT(*),
                AVG(confidence),
                COUNT(DISTINCT prediction)
            FROM predictions
        """).fetchone()

    return {
        "total_predictions": data[0],
        "average_confidence": (
            round(data[1], 2) if data[1] is not None else 0
        ),
        "classes_detected": data[2]
    }


# Delete one prediction using its ID
def delete_prediction(prediction_id):

    with get_connection() as conn:

        cursor = conn.execute(
            "DELETE FROM predictions WHERE id = ?",
            (prediction_id,)
        )

        return cursor.rowcount > 0


# Delete all prediction history
def clear_history():

    with get_connection() as conn:

        cursor = conn.execute(
            "DELETE FROM predictions"
        )

        return cursor.rowcount
