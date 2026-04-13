"""
backend package — Person A's isolated attendance logic.
Import surface kept intentionally minimal to avoid coupling.
"""

from app.backend.database import AttendanceDB
from app.backend.logic import AttendanceLogic, TIMEOUT_SECONDS

__all__ = ["AttendanceDB", "AttendanceLogic", "TIMEOUT_SECONDS"]