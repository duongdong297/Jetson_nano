# backend/models.py
"""
Models for attendance system.
Lightweight dataclass mapping to SQLite rows.
"""

from dataclasses import dataclass
from typing import Optional
import sqlite3


@dataclass
class AttendanceLog:
    """
    Represents a single row in attendance_logs table.
    """
    id: Optional[int]
    name: str
    time_in: float
    time_out: Optional[float]

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "AttendanceLog":
        """
        Convert sqlite3.Row to AttendanceLog dataclass.
        """
        return cls(
            id=row["id"],
            name=row["name"],
            time_in=row["time_in"],
            time_out=row["time_out"],
        )