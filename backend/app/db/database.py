import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional


def get_db_path() -> Path:
    """
    Returns the absolute path to the SQLite database file.
    Can be overridden via SQLITE_DB_PATH environment variable for testing.
    """
    env_path = os.getenv("SQLITE_DB_PATH")
    if env_path:
        path = Path(env_path)
    else:
        # Default: backend/data/predictions.db
        base_dir = Path(__file__).resolve().parents[2]
        path = base_dir / "data" / "predictions.db"

    # Ensure parent data directory exists
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def get_db_connection(db_path: Optional[Path] = None) -> Generator[sqlite3.Connection, None, None]:
    """
    Safe context manager for SQLite connections.
    Automatically commits transactions and guarantees connection closure.
    """
    target_path = db_path or get_db_path()
    conn = sqlite3.connect(str(target_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Optional[Path] = None) -> None:
    """
    Initializes the SQLite database and creates the predictions table if it doesn't exist.
    Called automatically on application startup.
    """
    with get_db_connection(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                probabilities TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
        """)
        # Index on created_at for fast descending history retrieval
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_predictions_created_at
            ON predictions (created_at DESC);
        """)


def save_prediction(
    filename: str,
    predicted_class: str,
    confidence: float,
    probabilities: Dict[str, float],
    created_at: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> int:
    """
    Inserts a successful waste classification record into SQLite.
    Returns the inserted primary key ID.
    """
    # Sanitize filename (store only base name, never local directory paths)
    clean_filename = Path(filename).name if filename else "unnamed_image.jpg"
    timestamp = created_at or datetime.now(timezone.utc).isoformat()
    probs_json = json.dumps(probabilities)

    with get_db_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions (filename, predicted_class, confidence, probabilities, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (clean_filename, predicted_class, float(confidence), probs_json, timestamp),
        )
        return int(cursor.lastrowid)


def get_predictions(
    limit: int = 20,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """
    Retrieves recent prediction records ordered by newest first (descending).
    Bounded by limit parameter.
    """
    safe_limit = max(1, min(limit, 100))
    with get_db_connection(db_path) as conn:
        cursor = conn.execute(
            """
            SELECT id, filename, predicted_class, confidence, probabilities, created_at
            FROM predictions
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (safe_limit,),
        )
        rows = cursor.fetchall()

    records = []
    for row in rows:
        try:
            probs = json.loads(row["probabilities"])
        except Exception:
            probs = {}

        records.append({
            "id": row["id"],
            "filename": row["filename"],
            "predicted_class": row["predicted_class"],
            "confidence": round(float(row["confidence"]), 4),
            "probabilities": probs,
            "created_at": row["created_at"],
        })
    return records


def get_prediction_by_id(
    prediction_id: int,
    db_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Fetches a single prediction record by ID."""
    with get_db_connection(db_path) as conn:
        cursor = conn.execute(
            """
            SELECT id, filename, predicted_class, confidence, probabilities, created_at
            FROM predictions
            WHERE id = ?
            """,
            (prediction_id,),
        )
        row = cursor.fetchone()

    if not row:
        return None

    try:
        probs = json.loads(row["probabilities"])
    except Exception:
        probs = {}

    return {
        "id": row["id"],
        "filename": row["filename"],
        "predicted_class": row["predicted_class"],
        "confidence": round(float(row["confidence"]), 4),
        "probabilities": probs,
        "created_at": row["created_at"],
    }


def delete_prediction(
    prediction_id: int,
    db_path: Optional[Path] = None,
) -> bool:
    """
    Deletes a single prediction record by ID.
    Returns True if a record was deleted, False if no record matched.
    """
    with get_db_connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM predictions WHERE id = ?",
            (prediction_id,),
        )
        return cursor.rowcount > 0
