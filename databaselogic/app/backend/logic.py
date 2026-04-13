"""
backend/logic.py
================
Attendance state machine for the real-time face recognition system.

Core responsibilities:
- Maintain in-memory active_users dict (name → last_seen_timestamp)
- Detect new arrivals  → trigger time_in insert
- Detect departures    → trigger time_out update (after TIMEOUT_SECONDS gap)
- Expose process_detections() as the single interface point

Interface contract (DO NOT CHANGE):
    process_detections(detections: List[Dict], current_time: float)

    detections element schema:
        { "name": str, "track_id": int }

    Returns: None  (side-effects only)

Performance notes:
- All hot-path operations are O(n) where n = number of current detections
- Uses set difference for timeout detection — no nested loops
- DB writes are non-blocking (queued)
- Designed to be called from any thread; internal state guarded by a Lock
"""

import threading
import logging
from typing import Dict, List, Optional

from app.backend.database import AttendanceDB

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tuning constants
# ---------------------------------------------------------------------------

# Seconds without a detection before we record a departure
TIMEOUT_SECONDS: float = 10.0


class AttendanceLogic:
    """
    Stateful attendance manager.

    active_users structure (in-memory only):
        {
            name (str): last_seen_timestamp (float)
        }

    Lifecycle:
        1. Instantiate once at startup, passing a shared AttendanceDB instance.
        2. Call process_detections() every frame (or every N frames).
        3. Call shutdown() on exit to flush the DB write queue.
    """

    def __init__(self, db: AttendanceDB, timeout: float = TIMEOUT_SECONDS):
        self._db: AttendanceDB = db
        self._timeout: float = timeout

        # Primary mutable state — must be guarded by _lock for thread safety
        self._active_users: Dict[str, float] = {}   # name → last_seen_ts
        self._lock = threading.Lock()

        logger.info(
            "AttendanceLogic initialised (timeout=%.1fs)", timeout
        )

    # ------------------------------------------------------------------
    # Public interface — DO NOT change signature
    # ------------------------------------------------------------------

    def process_detections(
        self,
        detections: List[Dict],
        current_time: float,
    ) -> None:
        """
        Process a single frame's worth of face detections.

        Args:
            detections:   List of dicts, each with keys "name" (str)
                          and "track_id" (int).
            current_time: Unix timestamp for this frame (float).

        Returns:
            None  — all effects are via DB writes and internal state updates.

        Complexity: O(n) where n = len(detections)
        """
        # ---- 1. Build a set of names seen in this frame -----------------
        # Using a set for O(1) membership tests in step 3
        seen_names = {det["name"] for det in detections if det.get("name")}

        with self._lock:
            # ---- 2. Handle each detected person -------------------------
            for name in seen_names:
                self._handle_seen(name, current_time)

            # ---- 3. Check for timed-out users ---------------------------
            # Set difference: users we track but didn't see this frame
            missing = set(self._active_users.keys()) - seen_names
            for name in missing:
                self._handle_missing(name, current_time)

    # ------------------------------------------------------------------
    # Internal state machine helpers
    # ------------------------------------------------------------------

    def _handle_seen(self, name: str, current_time: float) -> None:
        """
        Called when `name` appears in the current frame.

        - If new: record time_in, add to active_users.
        - If already active: just refresh last_seen timestamp.

        Must be called with self._lock held.
        """
        if name not in self._active_users:
            # New arrival — only insert if no open record already exists
            # (guards against restarts / duplicate inserts)
            existing = self._db.get_open_record_id(name)
            if existing is None:
                self._db.insert_time_in(name, current_time)
                logger.info("ARRIVED: '%s' @ %.2f", name, current_time)
            else:
                # Open record exists (e.g. after a process restart); resume tracking
                logger.debug(
                    "Resuming tracking for '%s' (open record id=%d)",
                    name, existing,
                )

            # Register in active_users regardless
            self._active_users[name] = current_time

        else:
            # Already tracked — refresh last_seen (cheap dict write)
            self._active_users[name] = current_time

    def _handle_missing(self, name: str, current_time: float) -> None:
        """
        Called for a tracked user NOT seen in the current frame.

        - If the gap since last_seen exceeds TIMEOUT_SECONDS → record time_out.
        - Otherwise → do nothing (person may have blinked out of frame).

        Must be called with self._lock held.
        """
        last_seen = self._active_users[name]
        elapsed = current_time - last_seen

        if elapsed >= self._timeout:
            self._db.update_time_out(name, last_seen)   # Use last_seen as time_out
            del self._active_users[name]                # Remove from active tracking
            logger.info(
                "DEPARTED: '%s' (last_seen=%.2f, gap=%.1fs)",
                name, last_seen, elapsed,
            )
        # else: still within grace period — keep tracking silently

    # ------------------------------------------------------------------
    # Introspection (optional, useful for monitoring / Person B)
    # ------------------------------------------------------------------

    def get_active_users(self) -> Dict[str, float]:
        """
        Return a *snapshot* of active_users at this moment.
        Thread-safe copy — safe to call from any thread.
        """
        with self._lock:
            return dict(self._active_users)  # Shallow copy is sufficient

    def get_active_count(self) -> int:
        """Return number of currently tracked users."""
        with self._lock:
            return len(self._active_users)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def shutdown(self) -> None:
        """
        Flush all pending DB writes and release resources.
        Call this when the pipeline is stopping.
        """
        logger.info("AttendanceLogic shutting down…")
        self._db.flush()
        logger.info("AttendanceLogic shutdown complete.")