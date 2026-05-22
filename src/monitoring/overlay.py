"""
monitoring/overlay.py
=====================
OpenCV drawing utilities — bounding boxes, labels, and the metrics HUD.

All public functions accept a raw NumPy BGR frame, draw on a **copy**
(non-destructive), and return it.  Passing ``None`` is safe; the function
returns ``None`` immediately without raising.

Design guidelines
-----------------
* No hard-coded pixel positions — use relative margins so the HUD adapts
  to any resolution.
* Colour and font constants live at the top of the file for easy tweaking.
* cv2 is imported lazily so the module can be imported on machines where
  OpenCV is not installed (tests mock the frame as None anyway).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from databaselogic.app.core.types import FaceDetection, RuntimeMetrics
from src.common.logger import setup_logger

logger = setup_logger(__name__)

# ---------------------------------------------------------------------------
# Visual constants — tweak here, not inside functions
# ---------------------------------------------------------------------------

# HUD text
_FONT = None           # resolved to cv2.FONT_HERSHEY_SIMPLEX at call time
_FONT_SCALE = 0.55
_FONT_THICKNESS = 1
_LINE_HEIGHT = 22      # pixels between HUD lines
_MARGIN_X = 10        # pixels from left edge
_MARGIN_Y = 22        # pixels from top edge for first line

# Colours (BGR)
_COLOR_HUD_BG = (0, 0, 0)           # semi-transparent background rectangle
_COLOR_HUD_TEXT = (0, 255, 0)       # green HUD text
_COLOR_BBOX_KNOWN = (0, 255, 0)     # green bounding box for known faces
_COLOR_BBOX_UNKNOWN = (0, 0, 255)   # red bounding box for unknown faces
_COLOR_LABEL_BG = (0, 0, 0)        # label background
_COLOR_LABEL_TEXT = (255, 255, 255) # white label text
_HUD_BG_ALPHA = 0.45                # opacity of HUD background overlay


def _fmt(value: float | None, suffix: str = "") -> str:
    """Format a metric value; show 'N/A' when the value is None."""
    return f"{value:.1f}{suffix}" if value is not None else "N/A"


def draw_overlay(
    frame: np.ndarray | None,
    metrics: RuntimeMetrics,
    detections: list[FaceDetection] | None = None,
) -> np.ndarray | None:
    """
    Draw the metrics HUD (and optional face bounding boxes) onto *frame*.

    Parameters
    ----------
    frame:
        BGR frame as a NumPy array.  If ``None``, the function returns
        ``None`` immediately — safe to call before the camera is ready.
    metrics:
        Most recent runtime metrics snapshot (from :class:`~monitor.Monitor`).
    detections:
        Optional list of face detections to draw bounding boxes for.
        Pass ``None`` or ``[]`` to skip detection drawing.

    Returns
    -------
    np.ndarray | None
        Annotated copy of *frame*, or ``None`` when *frame* is ``None``.

    Examples
    --------
    >>> draw_overlay(None, RuntimeMetrics())  # safe no-op
    >>> # draw_overlay(frame, metrics, detections)
    """
    if frame is None:
        return None

    try:
        import cv2
    except ImportError:
        logger.warning("cv2 not available — overlay skipped.")
        return frame

    # Work on a copy so we never mutate the caller's buffer.
    out = frame.copy()

    # Draw face detections first (underneath the HUD).
    if detections:
        out = _draw_detections(out, detections, cv2)

    # Draw the HUD panel on top.
    out = _draw_hud(out, metrics, cv2)

    return out


# ---------------------------------------------------------------------------
# Internal drawing helpers
# ---------------------------------------------------------------------------

def _draw_hud(frame: np.ndarray, metrics: RuntimeMetrics, cv2) -> np.ndarray:
    """
    Render a semi-transparent metrics panel in the top-left corner.

    Lines displayed
    ---------------
    * FPS
    * Latency (ms)
    * CPU %
    * RAM %
    * GPU % (hidden when None — non-Jetson hosts)
    * Temp °C (hidden when None — non-Jetson hosts)
    """
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Build the list of lines to display; skip None Jetson fields.
    lines: list[str] = [
        f"FPS     : {_fmt(metrics.fps)}",
        f"Latency : {_fmt(metrics.latency_ms, ' ms')}",
        f"CPU     : {_fmt(metrics.cpu_percent, '%')}",
        f"RAM     : {_fmt(metrics.ram_percent, '%')}",
    ]
    if metrics.gpu_percent is not None:      # Jetson only
        lines.append(f"GPU     : {_fmt(metrics.gpu_percent, '%')}")
    if metrics.temperature_c is not None:    # Jetson only
        lines.append(f"Temp    : {_fmt(metrics.temperature_c, ' C')}")

    # Measure the widest line to size the background rectangle.
    (max_w, text_h), _ = cv2.getTextSize(
        max(lines, key=len), font, _FONT_SCALE, _FONT_THICKNESS
    )
    panel_h = _LINE_HEIGHT * len(lines) + 8
    panel_w = max_w + _MARGIN_X * 2

    # Semi-transparent background via weighted blend.
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), _COLOR_HUD_BG, thickness=-1)
    cv2.addWeighted(overlay, _HUD_BG_ALPHA, frame, 1 - _HUD_BG_ALPHA, 0, dst=frame)

    # Draw each text line.
    for i, line in enumerate(lines):
        y = _MARGIN_Y + i * _LINE_HEIGHT
        cv2.putText(
            frame, line,
            (_MARGIN_X, y),
            font, _FONT_SCALE,
            _COLOR_HUD_TEXT,
            _FONT_THICKNESS,
            cv2.LINE_AA,
        )

    return frame


def _draw_detections(
    frame: np.ndarray,
    detections: list[FaceDetection],
    cv2,
) -> np.ndarray:
    """
    Draw a bounding box and name label for every detection.

    * Green box  → recognised (name != "Unknown")
    * Red box    → unrecognised
    """
    font = cv2.FONT_HERSHEY_SIMPLEX

    for det in detections:
        if det.bbox is None:
            continue

        x, y, w, h = det.bbox
        is_known = det.name != "Unknown"
        box_color = _COLOR_BBOX_KNOWN if is_known else _COLOR_BBOX_UNKNOWN

        # Bounding box.
        cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, thickness=2)

        # Label: "Name (conf%)"
        label = f"{det.name} ({det.confidence * 100:.0f}%)"
        (lw, lh), baseline = cv2.getTextSize(label, font, _FONT_SCALE, _FONT_THICKNESS)

        # Label background above the bounding box.
        label_y = max(y - lh - baseline - 4, 0)
        cv2.rectangle(
            frame,
            (x, label_y),
            (x + lw + 4, label_y + lh + baseline + 4),
            _COLOR_LABEL_BG,
            thickness=-1,
        )
        cv2.putText(
            frame, label,
            (x + 2, label_y + lh + 2),
            font, _FONT_SCALE,
            _COLOR_LABEL_TEXT,
            _FONT_THICKNESS,
            cv2.LINE_AA,
        )

    return frame
