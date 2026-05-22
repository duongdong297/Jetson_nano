"""
monitoring/metrics.py
=====================
Performance and resource metric collectors.

Classes
-------
FPSMeter      – Smoothed FPS + latency tracker (moving average).
ResourceStats – CPU / RAM via psutil; GPU / Temp via jtop (Jetson only).

Platform notes
--------------
* psutil  → available everywhere (Linux, macOS, Windows).
* jtop    → NVIDIA Jetson only.  On any non-Jetson machine the import will
            fail silently; gpu_percent and temperature_c will be ``None``.
"""

from __future__ import annotations

import collections
from typing import Any

import psutil

from src.common.logger import setup_logger

logger = setup_logger(__name__)

# ---------------------------------------------------------------------------
# Optional Jetson dependency — fail silently on non-Jetson hardware
# ---------------------------------------------------------------------------
try:
    from jtop import jtop as _jtop_cls  # type: ignore[import]
    _JTOP_AVAILABLE = True
except ImportError:
    _jtop_cls = None
    _JTOP_AVAILABLE = False
    logger.debug(
        "jtop not found — GPU / temperature metrics will be None (non-Jetson host)."
    )


# ---------------------------------------------------------------------------
# FPSMeter
# ---------------------------------------------------------------------------

class FPSMeter:
    """
    Compute smoothed FPS and latency using a fixed-size sliding window.

    Each time a frame completes, call :meth:`update` with the elapsed wall-
    clock time for that frame.  The returned FPS is the moving average over
    the last ``window_size`` frames, which prevents noisy single-frame spikes
    from distorting the display.

    Parameters
    ----------
    window_size:
        Number of recent frame latencies to include in the moving average.
        Larger values produce smoother readings but respond more slowly to
        real throughput changes.  Default: 30 frames ≈ ~1 second at 30 FPS.

    Examples
    --------
    >>> meter = FPSMeter(window_size=5)
    >>> fps, latency_ms = meter.update(0.033)
    >>> round(fps, 1)
    30.3
    """

    def __init__(self, window_size: int = 30) -> None:
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        self._window_size = window_size
        # Deque capped at window_size; oldest sample drops off automatically.
        self._latencies: collections.deque[float] = collections.deque(maxlen=window_size)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, latency_seconds: float) -> tuple[float, float]:
        """
        Record one frame's latency and return smoothed FPS + current latency.

        Parameters
        ----------
        latency_seconds:
            Wall-clock time (seconds) taken to process the most recent frame.
            Values ``<= 0`` are clamped to a tiny epsilon to avoid division-
            by-zero; they do **not** raise an exception.

        Returns
        -------
        tuple[float, float]
            ``(fps, latency_ms)`` where *fps* is the moving-average frames
            per second and *latency_ms* is the current frame latency converted
            to milliseconds.
        """
        # Clamp non-positive latency — avoids ZeroDivisionError safely.
        safe_latency = max(latency_seconds, 1e-9)

        self._latencies.append(safe_latency)

        # Moving average: sum of window / number of samples in window.
        avg_latency = sum(self._latencies) / len(self._latencies)
        fps = 1.0 / avg_latency
        latency_ms = safe_latency * 1_000.0  # convert s → ms

        return fps, latency_ms

    def reset(self) -> None:
        """Clear accumulated samples (call after a camera re-open / seek)."""
        self._latencies.clear()


# ---------------------------------------------------------------------------
# ResourceStats
# ---------------------------------------------------------------------------

class ResourceStats:
    """
    Snapshot collector for system resource utilisation.

    CPU and RAM are sampled via :mod:`psutil` (cross-platform).
    GPU utilisation and SoC temperature are sampled via ``jtop``
    **(Jetson only)** and return ``None`` on all other hardware.

    Examples
    --------
    >>> stats = ResourceStats()
    >>> data = stats.get_stats()
    >>> sorted(data.keys())
    ['cpu_percent', 'gpu_percent', 'ram_percent', 'temperature_c']
    """

    def get_stats(self) -> dict[str, float | None]:
        """
        Collect and return a point-in-time resource snapshot.

        Returns
        -------
        dict
            Always contains exactly these four keys:

            * ``cpu_percent``   – CPU utilisation 0–100, or ``None`` on error.
            * ``gpu_percent``   – GPU utilisation 0–100 (Jetson only), else ``None``.
            * ``ram_percent``   – RAM utilisation 0–100, or ``None`` on error.
            * ``temperature_c`` – SoC temperature in °C (Jetson only), else ``None``.
        """
        cpu = self._read_cpu()
        ram = self._read_ram()
        gpu, temp = self._read_jetson()  # always (None, None) on non-Jetson

        return {
            "cpu_percent": cpu,
            "gpu_percent": gpu,
            "ram_percent": ram,
            "temperature_c": temp,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _read_cpu() -> float | None:
        """Sample CPU utilisation via psutil (cross-platform, non-blocking)."""
        try:
            # interval=None → non-blocking; returns % since the last call.
            # First call in a new process typically returns 0.0 — acceptable.
            return psutil.cpu_percent(interval=None)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not read CPU percent: %s", exc)
            return None

    @staticmethod
    def _read_ram() -> float | None:
        """Sample RAM utilisation via psutil (cross-platform)."""
        try:
            return psutil.virtual_memory().percent
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not read RAM percent: %s", exc)
            return None

    @staticmethod
    def _read_jetson() -> tuple[float | None, float | None]:
        """
        Sample GPU utilisation and SoC temperature via jtop.

        **This method only returns real values on NVIDIA Jetson devices.**
        On all other hardware it returns ``(None, None)`` without raising.

        Returns
        -------
        tuple[float | None, float | None]
            ``(gpu_percent, temperature_c)``
        """
        # [JETSON ONLY] — jtop is not installed on standard Linux / Windows.
        if not _JTOP_AVAILABLE:
            return None, None

        try:
            # Open a short-lived jtop session for a single sample.
            with _jtop_cls() as jetson:  # type: ignore[operator]
                gpu_percent: float | None = None
                temp_c: float | None = None

                # [JETSON ONLY] GPU key name may vary by JetPack version.
                gpu_stats = jetson.stats.get("GPU", {})
                if isinstance(gpu_stats, dict):
                    gpu_percent = gpu_stats.get("val")
                elif isinstance(gpu_stats, (int, float)):
                    gpu_percent = float(gpu_stats)

                # [JETSON ONLY] Prefer board temperature; fall back to first zone.
                temps: dict[str, Any] = getattr(jetson, "temperature", {})
                if temps:
                    temp_c = temps.get("Tboard") or next(iter(temps.values()), None)

            return gpu_percent, temp_c

        except Exception as exc:  # noqa: BLE001
            # Jetson-specific failure → non-fatal, degrade gracefully.
            logger.debug("jtop read failed (non-fatal): %s", exc)
            return None, None
