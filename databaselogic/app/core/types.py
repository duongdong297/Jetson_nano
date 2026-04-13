"""
app/core/types.py
=================
Single source of truth for ALL shared data structures.

Rules:
  - This file is FROZEN after initial design sign-off.
  - Neither Person A nor Person B should modify it without a team-wide
    decision, because any change here propagates to every module.
  - Keep structures minimal — add a field only when ALL consumers need it.
  - Use TypedDict so structure is enforced at type-check time (mypy / pyright)
    with zero runtime overhead.
"""

from typing import TypedDict


class Detection(TypedDict):
    """
    Represents a single recognised face in one video frame.

    Fields
    ------
    name : str
        The recognised person's name, or a placeholder such as "Unknown"
        when the face could not be matched.

    track_id : int
        A unique, stable integer assigned by the object tracker for the
        duration of a contiguous appearance.  Resets between sessions.
        Used by logic to correlate detections across frames without relying
        on name-matching alone.
    """

    name:     str
    track_id: int