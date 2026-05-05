

from __future__ import annotations

import logging
import threading
import time

from app.core.types import RuntimeMetrics
from app.monitoring.metrics import ResourceStats

logger = logging.getLogger("face_attendance.monitor")


class Monitor:
   

    def __init__(
        self,
        metrics_queue=None,
        resource_interval_seconds: float = 2.0,
    ) -> None:
        self._queue = metrics_queue
        self._interval = max(resource_interval_seconds, 0.1)  # sanity floor

        self._resource_stats = ResourceStats()

        # latest_metrics is the single source of truth; protected by _lock.
        self.latest_metrics: RuntimeMetrics = RuntimeMetrics()

        self._lock = threading.Lock()
        self._running = False
        self._resource_thread: threading.Thread | None = None

    # ── lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
       
        if self._running:
            logger.warning("Monitor.start() called while already running — ignored.")
            return

        self._running = True
        self._resource_thread = threading.Thread(
            target=self._resource_loop,
            name="monitor-resources",
            daemon=True,  # dies with the main process automatically
        )
        self._resource_thread.start()
        logger.info("Monitor started (resource interval: %.1f s).", self._interval)

    def stop(self) -> None:
        """
        Signal the background thread to stop and wait for it to finish.

        Safe to call multiple times or if start() was never called.
        """
        self._running = False
        if self._resource_thread and self._resource_thread.is_alive():
            self._resource_thread.join(timeout=self._interval + 1.0)
            logger.info("Monitor stopped.")

    # ── public API ────────────────────────────────────────────────────────────

    def update_metrics(self, fps: float, latency_ms: float) -> None:
        """
        Update FPS and latency from the pipeline (called once per frame).

        This method is designed to be called from the camera/inference thread.
        It is non-blocking and thread-safe.

        Args:
            fps:        Current smoothed frames per second.
            latency_ms: Current frame processing latency in milliseconds.
        """
        with self._lock:
            self.latest_metrics.fps = fps
            self.latest_metrics.latency_ms = latency_ms

        # Optionally push a snapshot to the queue (non-blocking, drop if full)
        if self._queue is not None:
            snapshot = self.get_latest_metrics()
            try:
                self._queue.put_nowait(snapshot)
            except Exception:
                pass  # queue.Full — drop silently; monitoring is non-critical

    def update_resources(self) -> None:
        
        stats = self._resource_stats.get_stats()
        with self._lock:
            self.latest_metrics.cpu_percent = stats["cpu_percent"]
            self.latest_metrics.gpu_percent = stats["gpu_percent"]
            self.latest_metrics.ram_percent = stats["ram_percent"]
            self.latest_metrics.temperature_c = stats["temperature_c"]

    def get_latest_metrics(self) -> RuntimeMetrics:

        with self._lock:
            return RuntimeMetrics(
                fps=self.latest_metrics.fps,
                latency_ms=self.latest_metrics.latency_ms,
                cpu_percent=self.latest_metrics.cpu_percent,
                gpu_percent=self.latest_metrics.gpu_percent,
                ram_percent=self.latest_metrics.ram_percent,
                temperature_c=self.latest_metrics.temperature_c,
            )

    def print_console(self) -> None:
        
        m = self.get_latest_metrics()

        def _fmt(val: float | None, unit: str = "%") -> str:
            return f"{val:.1f}{unit}" if val is not None else "N/A"

        print(
            f"[Monitor] "
            f"FPS={_fmt(m.fps, '')}  "
            f"Latency={_fmt(m.latency_ms, 'ms')}  "
            f"CPU={_fmt(m.cpu_percent)}  "
            f"GPU={_fmt(m.gpu_percent)}  "
            f"RAM={_fmt(m.ram_percent)}  "
            f"Temp={_fmt(m.temperature_c, 'C')}"
        )

    # ── private ───────────────────────────────────────────────────────────────

    def _resource_loop(self) -> None:
        """Background loop: sample resources every _interval seconds."""
        while self._running:
            try:
                self.update_resources()
            except Exception as exc:
                logger.debug("Resource update error: %s", exc)
            time.sleep(self._interval)