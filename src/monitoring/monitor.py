"""
monitoring/monitor.py
=====================
Monitor: thread-safe metrics hub for the Face Attendance System.

Responsibilities
----------------
1. Own the canonical ``latest_metrics: RuntimeMetrics`` snapshot.
2. Run a background thread that samples CPU / GPU / RAM / Temp at a
   configurable interval without blocking the camera / inference loop.
3. Expose ``update_metrics()`` so the camera loop can push FPS + latency
   into the snapshot from its own thread safely.
4. Expose ``print_console()`` for headless / debug deployments.

Thread safety
-------------
All reads and writes to ``_latest`` go through ``self._lock`` so callers
never see a partially-updated struct regardless of which thread is writing.
"""

from __future__ import annotations

import threading
import time

from databaselogic.app.core.types import RuntimeMetrics
from src.monitoring.metrics import FPSMeter, ResourceStats
from src.common.logger import setup_logger

logger = setup_logger(__name__)


class Monitor:
    """
    Thread-safe hub that aggregates pipeline and system metrics.

    Parameters
    ----------
    metrics_queue:
        Optional legacy queue (kept for pipeline compatibility).
        Not used internally — Monitor now owns its own resource thread.
    resource_interval_seconds:
        How often (seconds) the background thread samples CPU / GPU / RAM /
        temperature.  Default: 2.0 s.

    Examples
    --------
    >>> mon = Monitor(resource_interval_seconds=1.0)
    >>> mon.start()
    >>> mon.update_metrics(fps=29.5, latency_ms=33.0)
    >>> m = mon.get_latest_metrics()
    >>> mon.stop()
    """

    def __init__(
        self,
        metrics_queue=None,       # kept for pipeline API compatibility
        resource_interval_seconds: float = 2.0,
    ) -> None:
        # --- Public state (access via property / methods only) ---
        self.latest_metrics: RuntimeMetrics = RuntimeMetrics()

        # --- Internal helpers ---
        self._resource_stats = ResourceStats()
        self._lock = threading.Lock()
        self._interval = resource_interval_seconds

        # --- Background resource thread ---
        self._running: bool = False
        self.resource_thread: threading.Thread = threading.Thread(
            target=self._resource_loop,
            name="Monitor-ResourceThread",
            daemon=True,
        )

        # Accept queue for compatibility but do not drain it in this class.
        self._queue = metrics_queue

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """
        Start the background resource-sampling thread.

        Safe to call only once.  Calling again after the thread is already
        running has no effect and logs a warning.
        """
        if self._running:
            logger.warning("Monitor.start() called but thread is already running.")
            return
        self._running = True
        self.resource_thread.start()
        logger.info("Monitor started (resource interval=%.1fs).", self._interval)

    def stop(self, timeout: float = 3.0) -> None:
        """
        Signal the background thread to stop and wait for it to finish.

        Parameters
        ----------
        timeout:
            Maximum seconds to block waiting for the thread to exit.
        """
        logger.info("Monitor: stop requested.")
        self._running = False
        self.resource_thread.join(timeout=timeout)
        if self.resource_thread.is_alive():
            logger.warning("Monitor resource thread did not stop within %.1fs.", timeout)
        else:
            logger.info("Monitor stopped.")

    def is_alive(self) -> bool:
        """Return ``True`` when the background thread is still running."""
        return self.resource_thread.is_alive()

    # ------------------------------------------------------------------
    # Metric update API (called from camera / inference thread)
    # ------------------------------------------------------------------

    def update_metrics(self, fps: float, latency_ms: float) -> None:
        """
        Update FPS and latency from the camera / inference loop.

        This method is called on the **camera thread** — the lock ensures
        the resource thread cannot overwrite these fields concurrently.

        Parameters
        ----------
        fps:
            Smoothed frames per second (e.g. from :class:`~metrics.FPSMeter`).
        latency_ms:
            Most recent frame latency in milliseconds.
        """
        with self._lock:
            self.latest_metrics.fps = fps
            self.latest_metrics.latency_ms = latency_ms

    def update_resources(self) -> None:
        """
        Sample CPU / GPU / RAM / temperature and merge into ``latest_metrics``.

        Called periodically by the background resource thread, but can also
        be called manually (e.g. in unit tests).
        """
        stats = self._resource_stats.get_stats()
        with self._lock:
            self.latest_metrics.cpu_percent = stats["cpu_percent"]
            self.latest_metrics.gpu_percent = stats["gpu_percent"]
            self.latest_metrics.ram_percent = stats["ram_percent"]
            self.latest_metrics.temperature_c = stats["temperature_c"]

    # ------------------------------------------------------------------
    # Read API
    # ------------------------------------------------------------------

    def get_latest_metrics(self) -> RuntimeMetrics:
        """
        Return a thread-safe copy of the most recent metrics snapshot.

        Returns
        -------
        RuntimeMetrics
            Shallow copy — safe to read from any thread without holding the lock.
        """
        with self._lock:
            # Return a copy so callers cannot mutate shared state.
            m = self.latest_metrics
            return RuntimeMetrics(
                fps=m.fps,
                latency_ms=m.latency_ms,
                cpu_percent=m.cpu_percent,
                gpu_percent=m.gpu_percent,
                ram_percent=m.ram_percent,
                temperature_c=m.temperature_c,
            )

    def print_console(self) -> None:
        """
        Print a formatted metrics summary to stdout.

        Useful for headless deployments (no OpenCV window) and quick
        debugging.  Uses ``None`` → ``"N/A"`` for Jetson-only fields.

        Example output::

            [Monitor] FPS: 29.5 | Latency: 33.8 ms | CPU: 42.1% | RAM: 61.3% | GPU: N/A | Temp: N/A
        """
        m = self.get_latest_metrics()

        def _fmt(value: float | None, suffix: str = "") -> str:
            return f"{value:.1f}{suffix}" if value is not None else "N/A"

        print(
            f"[Monitor] "
            f"FPS: {_fmt(m.fps)} | "
            f"Latency: {_fmt(m.latency_ms, ' ms')} | "
            f"CPU: {_fmt(m.cpu_percent, '%')} | "
            f"RAM: {_fmt(m.ram_percent, '%')} | "
            f"GPU: {_fmt(m.gpu_percent, '%')} | "
            f"Temp: {_fmt(m.temperature_c, ' °C')}"
        )

    # ------------------------------------------------------------------
    # Background thread body
    # ------------------------------------------------------------------

    def _resource_loop(self) -> None:
        """
        Periodically call :meth:`update_resources` until :meth:`stop` is called.

        Runs in the daemon thread started by :meth:`start`.  The sleep is
        broken into small chunks so ``stop()`` is responsive even with a
        long interval.
        """
        logger.debug("Monitor resource thread running.")
        while self._running:
            self.update_resources()

            # Sleep in 0.1 s ticks so stop() is noticed quickly.
            elapsed = 0.0
            tick = 0.1
            while self._running and elapsed < self._interval:
                time.sleep(tick)
                elapsed += tick

        logger.debug("Monitor resource thread exiting.")
