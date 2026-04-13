"""
backend/database.py
===================
Handles all SQLite operations for the attendance system.

Design goals:
- Lightweight: single-file SQLite DB, no ORM overhead
- Thread-safe: check_same_thread=False + threading.Lock
- Non-blocking: write queue drains in a background daemon thread
- Jetson-safe: no heavy imports, O(1) per operation

Schema:
    attendance_logs(
        id       INTEGER PRIMARY KEY AUTOINCREMENT,
        name     TEXT    NOT NULL,
        time_in  REAL    NOT NULL,   -- Unix timestamp (float)
        time_out REAL                 -- NULL until the person leaves
    )
"""

import sqlite3
import threading
import queue
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DB_PATH = "attendance.db"           # Override at construction time if needed
QUEUE_MAXSIZE = 200                 # Back-pressure cap; prevents runaway memory


class AttendanceDB:
    """
    Manages the SQLite attendance_logs table.

    All writes are dispatched to an internal queue and executed by a
    single background worker thread, keeping the main/video thread free.

    Read operations (get_open_record) are synchronous but fast (indexed lookup).
    """

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._lock = threading.Lock()          # Guards direct/read connections
        self._write_queue: queue.Queue = queue.Queue(maxsize=QUEUE_MAXSIZE)

        # Primary connection for synchronous reads (thread-safe mode)
        self._conn = sqlite3.connect(
            db_path,
            check_same_thread=False,           # We guard manually with _lock
        )
        self._conn.row_factory = sqlite3.Row   # dict-style row access
        self._create_table()

        # Start background writer — daemon=True so it exits with the main process
        self._writer_thread = threading.Thread(
            target=self._write_worker,
            name="DB-WriteWorker",
            daemon=True,
        )
        self._writer_thread.start()
        logger.debug("AttendanceDB initialised at '%s'", db_path)

    # ------------------------------------------------------------------
    # Schema setup
    # ------------------------------------------------------------------

    def _create_table(self) -> None:
        """Create attendance_logs table if it does not already exist."""
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS attendance_logs (
                    id       INTEGER PRIMARY KEY AUTOINCREMENT,
                    name     TEXT    NOT NULL,
                    time_in  REAL    NOT NULL,
                    time_out REAL
                )
                """
            )
            # Index on name speeds up the "find open record" lookup
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_name
                ON attendance_logs (name)
                """
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def insert_time_in(self, name: str, time_in: float) -> None:
        """
        Queue an INSERT for a new attendance record.
        Non-blocking — enqueues a task for the background writer.
        """
        self._enqueue(("insert", name, time_in))

    def update_time_out(self, name: str, time_out: float) -> None:
        """
        Queue an UPDATE setting time_out on the most recent open record
        (where time_out IS NULL) for this name.
        Non-blocking — enqueues a task for the background writer.
        """
        self._enqueue(("update", name, time_out))

    def get_open_record_id(self, name: str) -> Optional[int]:
        """
        Return the id of the most recent open record (time_out IS NULL)
        for `name`, or None if no open record exists.

        Synchronous — used by logic layer before deciding to insert/update.
        Fast because of the (name) index.
        """
        with self._lock:
            cur = self._conn.execute(
                """
                SELECT id FROM attendance_logs
                WHERE name = ? AND time_out IS NULL
                ORDER BY time_in DESC
                LIMIT 1
                """,
                (name,),
            )
            row = cur.fetchone()
        return row["id"] if row else None

    def flush(self) -> None:
        """
        Block until all queued writes have been committed.
        Call this on shutdown or before reading for reporting.
        """
        self._write_queue.join()

    def close(self) -> None:
        """Flush pending writes, then close the connection gracefully."""
        self.flush()
        with self._lock:
            self._conn.close()
        logger.debug("AttendanceDB closed.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _enqueue(self, task: tuple) -> None:
        """Put a write task on the queue; drop silently if queue is full."""
        try:
            self._write_queue.put_nowait(task)
        except queue.Full:
            logger.warning("DB write queue full — dropping task: %s", task[0])

    def _write_worker(self) -> None:
        """
        Background thread: drains the write queue one task at a time.
        Uses a *separate* connection so reads on the main thread never block.
        """
        # Each thread must open its own connection in SQLite
        worker_conn = sqlite3.connect(self.db_path, check_same_thread=False)
        logger.debug("DB write worker started.")

        while True:
            task = self._write_queue.get()  # Blocks until work arrives

            try:
                op = task[0]

                if op == "insert":
                    _, name, time_in = task
                    worker_conn.execute(
                        "INSERT INTO attendance_logs (name, time_in) VALUES (?, ?)",
                        (name, time_in),
                    )
                    worker_conn.commit()
                    logger.debug("INSERT time_in for '%s' @ %.2f", name, time_in)

                elif op == "update":
                    _, name, time_out = task
                    worker_conn.execute(
                        """
                        UPDATE attendance_logs
                        SET    time_out = ?
                        WHERE  name     = ?
                          AND  time_out IS NULL
                        ORDER  BY time_in DESC
                        LIMIT  1
                        """,
                        (time_out, name),
                    )
                    worker_conn.commit()
                    logger.debug("UPDATE time_out for '%s' @ %.2f", name, time_out)

            except sqlite3.Error as exc:
                logger.error("DB write error (%s): %s", task[0], exc)

            finally:
                # Always mark the task done so flush() can unblock
                self._write_queue.task_done()