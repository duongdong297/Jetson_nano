

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from app.core.types import RuntimeMetrics

logger = logging.getLogger("face_attendance.overlay")

# ── Layout constants ──────────────────────────────────────────────────────────
_FONT = None          # resolved lazily after cv2 is imported
_FONT_SCALE = 0.55
_THICKNESS = 1
_LINE_HEIGHT = 22     # pixels between text baselines
_MARGIN_X = 10        # left margin
_MARGIN_Y = 20        # top margin (baseline of first line)
_BG_ALPHA = 0.45      # background rectangle transparency
_BG_PADDING = 6       # extra pixels around text block
_TEXT_COLOR = (255, 255, 255)   # white
_BG_COLOR = (0, 0, 0)           # black


def _fmt(val: float | None, unit: str = "%", decimals: int = 1) -> str:
    """Format a nullable float for display."""
    if val is None:
        return "N/A"
    return f"{val:.{decimals}f}{unit}"


def draw_overlay(
    frame,
    metrics: RuntimeMetrics,
) -> Optional[np.ndarray]:
    
    if frame is None:
        return None

    # Import cv2 lazily so the module can be imported in environments where
    # OpenCV is unavailable (e.g. during unit tests that skip rendering).
    try:
        import cv2  # type: ignore[import]
    except ImportError:
        logger.warning("cv2 not available — overlay skipped.")
        return frame

    # Build the list of label-value pairs to render
    lines: list[str] = [
        f"FPS      : {_fmt(metrics.fps, '', 1)}",
        f"Latency  : {_fmt(metrics.latency_ms, ' ms', 1)}",
        f"CPU      : {_fmt(metrics.cpu_percent)}",
        f"GPU      : {_fmt(metrics.gpu_percent)}",
        f"RAM      : {_fmt(metrics.ram_percent)}",
        f"Temp     : {_fmt(metrics.temperature_c, ' C', 1)}",
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX

    # ── Measure text block dimensions ─────────────────────────────────────────
    max_width = 0
    for line in lines:
        (w, _), _ = cv2.getTextSize(line, font, _FONT_SCALE, _THICKNESS)
        max_width = max(max_width, w)

    block_h = len(lines) * _LINE_HEIGHT
    x0 = _MARGIN_X - _BG_PADDING
    y0 = _MARGIN_Y - _LINE_HEIGHT - _BG_PADDING
    x1 = _MARGIN_X + max_width + _BG_PADDING
    y1 = _MARGIN_Y + block_h - _LINE_HEIGHT // 2 + _BG_PADDING

    # ── Semi-transparent background rectangle ─────────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), _BG_COLOR, thickness=-1)
    cv2.addWeighted(overlay, _BG_ALPHA, frame, 1 - _BG_ALPHA, 0, frame)

    # ── Draw each text line ───────────────────────────────────────────────────
    for i, line in enumerate(lines):
        y = _MARGIN_Y + i * _LINE_HEIGHT
        cv2.putText(
            frame,
            line,
            (_MARGIN_X, y),
            font,
            _FONT_SCALE,
            _TEXT_COLOR,
            _THICKNESS,
            lineType=cv2.LINE_AA,
        )

    return frame