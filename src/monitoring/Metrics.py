"""
Performance and resource metrics collection.

Provides:
- FPSMeter  — smoothed FPS + latency tracking via a moving window.
- ResourceStats — CPU/RAM via psutil, GPU/temperature via jtop (Jetson only).

Import example::

    from app.monitoring.metrics import FPSMeter, ResourceStats
"""

from __future__ import annotations

import collections
import logging

import psutil

logger = logging.getLogger("face_attendance.metrics")

# ── Jetson-only: try to import jtop ──────────────────────────────────────────
# jtop is provided by the `jetson-stats` package and only works on NVIDIA Jetson.
# On regular laptops / desktops this import will fail silently; gpu_percent and
# temperature_c will simply be returned as None.
try:
    from jtop import jtop as _jtop  # type: ignore[import]

    _JTOP_AVAILABLE = True
except ImportError:
    _JTOP_AVAILABLE = False
    logger.debug("jtop not available — GPU/temperature metrics disabled (non-Jetson platform).")


class FPSMeter:
    """
    Tracks frames-per-second and per-frame latency using a sliding window.

    The FPS value is smoothed over the last *window_size* frames so that
    short spikes (e.g. a slow inference call) don't cause wild swings in the
    displayed number.

    Usage::

        meter = FPSMeter(window_size=30)
        fps, latency_ms = meter.update(latency_seconds=0.033)
    """

    def __init__(self, window_size: int = 30) -> None:
        """
        Args:
            window_size: Number of recent frames to average over. Must be >= 1.
        """
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")

        self._window_size = window_size
        # Deque of per-frame latencies in *seconds* (most recent at the right).
        self._latencies: collections.deque[float] = collections.deque(maxlen=window_size)

    def update(self, latency_seconds: float) -> tuple[float, float]:
        """
        Record a new frame and return smoothed FPS and latency.

        Args:
            latency_seconds: Wall-clock time taken to process the last frame,
                             in seconds. Values <= 0 are clamped to a tiny
                             positive epsilon to avoid division by zero.

        Returns:
            ``(fps, latency_ms)`` where *fps* is the moving-average FPS and
            *latency_ms* is the current frame latency in milliseconds.
        """
        # Guard against non-positive latency (clock glitch, first frame, etc.)
        safe_latency = max(latency_seconds, 1e-9)

        self._latencies.append(safe_latency)

        # Moving-average FPS over the window
        avg_latency = sum(self._latencies) / len(self._latencies)
        fps = 1.0 / avg_latency

        latency_ms = safe_latency * 1000.0
        return round(fps, 2), round(latency_ms, 2)

    @property
    def window_size(self) -> int:
        """The configured smoothing window size."""
        return self._window_size


class ResourceStats:
    """
    Snapshot of current system resource utilisation.

    CPU and RAM are read via *psutil* (cross-platform).
    GPU utilisation and SoC temperature are read via *jtop* and are only
    available on NVIDIA Jetson hardware.

    Usage::

        stats = ResourceStats()
        data = stats.get_stats()
        # {'cpu_percent': 34.2, 'gpu_percent': None, 'ram_percent': 61.0, 'temperature_c': None}
    """

    def get_stats(self) -> dict[str, float | None]:
        """
        Sample current resource metrics.

        Returns:
            Dictionary with keys:

            - ``cpu_percent``   -- CPU utilisation 0-100, or *None* on error.
            - ``gpu_percent``   -- GPU utilisation 0-100 (Jetson only), or *None*.
            - ``ram_percent``   -- RAM utilisation 0-100, or *None* on error.
            - ``temperature_c`` -- SoC/CPU temperature in degrees C (Jetson only), or *None*.
        """
        return {
            "cpu_percent": self._cpu(),
            "gpu_percent": self._gpu(),
            "ram_percent": self._ram(),
            "temperature_c": self._temperature(),
        }

    # ── private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _cpu() -> float | None:
        """CPU utilisation via psutil. Works on all platforms."""
        try:
            return psutil.cpu_percent(interval=None)
        except Exception as exc:
            logger.debug("cpu_percent failed: %s", exc)
            return None

    @staticmethod
    def _ram() -> float | None:
        """RAM utilisation via psutil. Works on all platforms."""
        try:
            return psutil.virtual_memory().percent
        except Exception as exc:
            logger.debug("ram_percent failed: %s", exc)
            return None

    @staticmethod
    def _gpu() -> float | None:
        """
        GPU utilisation via jtop.

        JETSON ONLY -- returns None on non-Jetson hardware or if jtop is not
        installed. Install with: ``pip install jetson-stats``
        """
        if not _JTOP_AVAILABLE:
            return None
        try:
            with _jtop() as jetson:
                gpu_info = jetson.gpu
                # jtop returns a dict of GPU engines; pick the first GPU util value.
                if isinstance(gpu_info, dict):
                    for val in gpu_info.values():
                        if isinstance(val, dict) and "status" in val:
                            return float(val["status"].get("load", 0))
                return None
        except Exception as exc:
            logger.debug("jtop GPU read failed: %s", exc)
            return None

    @staticmethod
    def _temperature() -> float | None:
        """
        SoC temperature via jtop.

        JETSON ONLY -- returns None on non-Jetson hardware or if jtop is not
        installed. Install with: ``pip install jetson-stats``
        """
        if not _JTOP_AVAILABLE:
            return None
        try:
            with _jtop() as jetson:
                temps = jetson.temperature
                # temps is a dict like {'CPU': 42.5, 'GPU': 40.0, ...}
                if isinstance(temps, dict):
                    return float(temps.get("CPU", next(iter(temps.values()), None)))
                return None
        except Exception as exc:
            logger.debug("jtop temperature read failed: %s", exc)
            return None