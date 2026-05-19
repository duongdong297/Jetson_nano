"""
core/types.py
=============
Shared data contracts for the Face Attendance System.

These dataclasses are the single source of truth for data flowing
between the backend (Person A) and monitoring (Person B) modules.
DO NOT add business logic here — only plain data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Detection layer
# ---------------------------------------------------------------------------

@dataclass
class FaceDetection:
    """
    Represents one face detected (and optionally recognised) in a single frame.

    Attributes
    ----------
    name:
        Recognised person's name, or ``"Unknown"`` when identification fails.
    track_id:
        Stable tracker ID across consecutive frames.  ``None`` if the tracker
        has not assigned an ID yet (e.g. first frame a face appears).
    confidence:
        Recognition confidence in the range ``[0.0, 1.0]``.
        Values below ``AppConfig.min_confidence`` should be treated as unknown.
    bbox:
        Bounding box as ``(x, y, w, h)`` in pixel coordinates relative to the
        original frame.  ``None`` when bbox information is unavailable.
    """

    name: str
    track_id: int | None
    confidence: float
    bbox: tuple[int, int, int, int] | None


# ---------------------------------------------------------------------------
# Frame layer
# ---------------------------------------------------------------------------

@dataclass
class FrameResult:
    """
    All detections produced by the inference pipeline for a single camera frame.

    Attributes
    ----------
    frame_id:
        Monotonically increasing counter (starts at 0) assigned by the camera
        loop.  Used for deduplication and ordering.
    timestamp:
        ``time.monotonic()`` value captured **before** inference runs, so
        latency can be measured downstream.
    detections:
        Zero or more :class:`FaceDetection` objects found in this frame.
        An empty list means no faces were detected.
    """

    frame_id: int
    timestamp: float
    detections: list[FaceDetection] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Metrics layer
# ---------------------------------------------------------------------------

@dataclass
class RuntimeMetrics:
    """
    Point-in-time snapshot of system and pipeline performance.

    All fields are optional so that partial metrics can be published without
    crashing — e.g. GPU metrics are only available on Jetson.

    Attributes
    ----------
    fps:
        Frames processed per second by the camera loop.
    latency_ms:
        End-to-end inference + queue latency in milliseconds.
    cpu_percent:
        CPU utilisation (0–100).  ``None`` if not yet measured.
    gpu_percent:
        GPU utilisation (0–100).  Jetson-specific; ``None`` on non-Jetson hosts.
    ram_percent:
        RAM utilisation (0–100).  ``None`` if not yet measured.
    temperature_c:
        SoC / CPU temperature in °C.  ``None`` if unavailable.
    """

    fps: float = 0.0
    latency_ms: float = 0.0
    cpu_percent: float | None = None
    gpu_percent: float | None = None
    ram_percent: float | None = None
    temperature_c: float | None = None
