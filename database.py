"""
database.py - SQLite storage for face embeddings
Stores: student name + ArcFace embedding (as binary blob)

Fix notes:
  - DB_PATH dung pathlib de build duong dan tuong doi canh file nay,
    hoat dong dung ca trong Docker (/app/data/) lan local (Windows/Mac/Linux).
  - Gioi han MAX_EMBEDDINGS_PER_NAME embedding moi nguoi de tranh insert
    trung khong gioi han, nhung van cho phep dang ky nhieu anh (3-5 anh
    khac goc de tang do chinh xac nhan dien).
"""

import sqlite3
import numpy as np
from pathlib import Path
from datetime import datetime

# Build path tuong doi: thu muc chua database.py -> data/faces.db
# Docker:  /app/database.py       -> /app/data/faces.db       (ok)
# Windows: C:\project\database.py -> C:\project\data\faces.db (ok)
DB_PATH = Path(__file__).parent / "data" / "faces.db"

# So embedding toi da cho moi nguoi - du de dang ky nhieu goc,
# nhung chan insert vo han do bug hoac thao tac nham.
MAX_EMBEDDINGS_PER_NAME = 10


def get_connection():
    """Open a connection to the SQLite database."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)  # tao thu muc neu chua co
    return sqlite3.connect(str(DB_PATH))


def init_db():
    """Create the faces table if it doesn't exist."""
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS faces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            embedding BLOB NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS attendance_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            time_in TEXT NOT NULL,
            time_out TEXT
        )
    """)
    conn.commit()
    conn.close()


def insert_attendance_time_in(name: str, t: datetime) -> int:
    """Một bản ghi mỗi lần vào; time_out cập nhật sau khi mất khung hình đủ lâu."""
    conn = get_connection()
    cur = conn.execute(
        "INSERT INTO attendance_logs (name, time_in, time_out) VALUES (?, ?, NULL)",
        (name, t.isoformat(timespec="seconds")),
    )
    conn.commit()
    rid = cur.lastrowid
    conn.close()
    return int(rid)


def update_attendance_time_out(log_id: int, t: datetime) -> None:
    conn = get_connection()
    conn.execute(
        "UPDATE attendance_logs SET time_out = ? WHERE id = ?",
        (t.isoformat(timespec="seconds"), log_id),
    )
    conn.commit()
    conn.close()


def list_attendance_logs(limit: int = 200):
    """
    Các bản ghi gần nhất: (id, name, time_in_iso, time_out_iso | None).
    """
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT id, name, time_in, time_out
        FROM attendance_logs
        ORDER BY time_in DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    conn.close()
    return rows


def clear_attendance_logs() -> None:
    conn = get_connection()
    conn.execute("DELETE FROM attendance_logs")
    conn.commit()
    conn.close()


def add_face(name: str, embedding: np.ndarray) -> tuple[bool, str]:
    """
    Save a face embedding for a student.
    Returns (success, message) - that bai neu vuot qua gioi han.
    """
    conn = get_connection()

    # Kiem tra so embedding hien tai cua nguoi nay
    count = conn.execute(
        "SELECT COUNT(*) FROM faces WHERE name = ?", (name,)
    ).fetchone()[0]

    if count >= MAX_EMBEDDINGS_PER_NAME:
        conn.close()
        return False, (
            f"'{name}' da co {count} anh dang ky "
            f"(toi da {MAX_EMBEDDINGS_PER_NAME}). "
            f"Xoa bot truoc khi dang ky them."
        )

    # Store numpy array as raw bytes
    embedding_bytes = embedding.astype(np.float32).tobytes()
    conn.execute(
        "INSERT INTO faces (name, embedding) VALUES (?, ?)", (name, embedding_bytes)
    )
    conn.commit()
    conn.close()
    return True, f"Da luu anh thu {count + 1} cho '{name}'."


def get_all_faces():
    """
    Load all stored faces from DB.
    Returns list of (name, embedding_array) tuples.
    """
    conn = get_connection()
    rows = conn.execute("SELECT name, embedding FROM faces").fetchall()
    conn.close()

    result = []
    for name, blob in rows:
        # Convert bytes back to numpy float32 array
        embedding = np.frombuffer(blob, dtype=np.float32)
        result.append((name, embedding))
    return result


def delete_face(name: str):
    """Remove all embeddings for a given name."""
    conn = get_connection()
    conn.execute("DELETE FROM faces WHERE name = ?", (name,))
    conn.commit()
    conn.close()


def list_registered_names() -> list[tuple[str, int]]:
    """Return a list of all unique registered names with embedding count."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT name, COUNT(*) as cnt FROM faces GROUP BY name ORDER BY name"
    ).fetchall()
    conn.close()
    # Returns list of (name, count) so UI can show e.g. "Nguyen Van A (3 anh)"
    return [(r[0], r[1]) for r in rows]