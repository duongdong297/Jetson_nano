"""
app/core/types.py
=================
Single source of truth for ALL shared data structures.

Rules:
  - This file is FROZEN after initial design sign-off.
@@ -11,9 +8,9 @@
  - Use TypedDict so structure is enforced at type-check time (mypy / pyright)
    with zero runtime overhead.
"""

from typing import TypedDict


class Detection(TypedDict):
    """
@@ -33,4 +30,104 @@ class Detection(TypedDict):
    """

    name:     str
    track_id: int
