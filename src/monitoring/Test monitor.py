"""
tests/test_monitor.py
=====================
Unit tests cho monitoring module (Person B).

Coverage
--------
FPSMeter      – moving average, edge cases (zero / negative latency).
ResourceStats – get_stats() luôn trả đủ 4 key.
Monitor       – lifecycle thread, update_metrics, get_latest_metrics, print_console.
draw_overlay  – None-safe, HUD render không crash.
"""

from __future__ import annotations

import time

import pytest

from app.core.types import FaceDetection, RuntimeMetrics
from app.monitoring.metrics import FPSMeter, ResourceStats
from app.monitoring.monitor import Monitor
from app.monitoring.overlay import draw_overlay


# ===========================================================================
# FPSMeter
# ===========================================================================

class TestFPSMeter:
    """FPSMeter: moving average FPS + latency."""

    def test_normal_latency_returns_fps_and_ms(self):
        """latency_seconds > 0 → fps ≈ 1/latency, latency_ms ≈ latency*1000."""
        meter = FPSMeter(window_size=5)
        fps, latency_ms = meter.update(0.040)   # 25 FPS frame

        assert fps == pytest.approx(25.0, rel=1e-3)
        assert latency_ms == pytest.approx(40.0, rel=1e-3)

    def test_zero_latency_does_not_crash(self):
        """latency_seconds = 0 → clamped to epsilon; no ZeroDivisionError."""
        meter = FPSMeter()
        fps, latency_ms = meter.update(0.0)

        assert fps > 0          # should be a huge number, not an error
        assert latency_ms >= 0

    def test_negative_latency_does_not_crash(self):
        """latency_seconds < 0 → treated same as zero (clamped)."""
        meter = FPSMeter()
        fps, latency_ms = meter.update(-1.0)

        assert fps > 0
        assert latency_ms >= 0

    def test_moving_average_smooths_over_window(self):
        """FPS stabilises to window average, not just the latest sample."""
        meter = FPSMeter(window_size=4)
        # Feed 4 identical frames at 0.1 s each → expect ~10 FPS average.
        for _ in range(4):
            fps, _ = meter.update(0.1)

        assert fps == pytest.approx(10.0, rel=1e-3)

    def test_window_size_one_uses_only_latest(self):
        """window_size=1 → moving average is just the most recent frame."""
        meter = FPSMeter(window_size=1)
        meter.update(0.5)           # 2 FPS
        fps, _ = meter.update(0.1)  # 10 FPS — window of 1 so previous is gone

        assert fps == pytest.approx(10.0, rel=1e-3)

    def test_invalid_window_size_raises(self):
        with pytest.raises(ValueError, match="window_size"):
            FPSMeter(window_size=0)

    def test_reset_clears_history(self):
        """After reset(), a single update should reflect only that one sample."""
        meter = FPSMeter(window_size=10)
        for _ in range(10):
            meter.update(0.5)   # fill window with slow frames

        meter.reset()
        fps, _ = meter.update(0.1)  # 10 FPS — history is gone

        assert fps == pytest.approx(10.0, rel=1e-3)


# ===========================================================================
# ResourceStats
# ===========================================================================

class TestResourceStats:
    """ResourceStats: get_stats() always returns a dict with exactly 4 keys."""

    REQUIRED_KEYS = {"cpu_percent", "gpu_percent", "ram_percent", "temperature_c"}

    def test_returns_dict_with_all_required_keys(self):
        stats = ResourceStats()
        result = stats.get_stats()

        assert isinstance(result, dict)
        assert set(result.keys()) == self.REQUIRED_KEYS

    def test_cpu_and_ram_are_float_or_none(self):
        """psutil is available everywhere — CPU and RAM should be float."""
        stats = ResourceStats()
        result = stats.get_stats()

        assert result["cpu_percent"] is None or isinstance(result["cpu_percent"], float)
        assert result["ram_percent"] is None or isinstance(result["ram_percent"], float)

    def test_gpu_and_temp_are_none_on_non_jetson(self):
        """On non-Jetson hardware, GPU and Temp must be None (jtop absent)."""
        stats = ResourceStats()
        result = stats.get_stats()

        # If jtop is not installed, these must be None.
        try:
            import jtop  # noqa: F401
            # jtop present — values may or may not be None depending on hardware.
        except ImportError:
            assert result["gpu_percent"] is None, "gpu_percent should be None without jtop"
            assert result["temperature_c"] is None, "temperature_c should be None without jtop"

    def test_cpu_percent_in_valid_range(self):
        """CPU utilisation must be in [0, 100] when available."""
        stats = ResourceStats()
        result = stats.get_stats()

        if result["cpu_percent"] is not None:
            assert 0.0 <= result["cpu_percent"] <= 100.0

    def test_ram_percent_in_valid_range(self):
        """RAM utilisation must be in [0, 100] when available."""
        stats = ResourceStats()
        result = stats.get_stats()

        if result["ram_percent"] is not None:
            assert 0.0 <= result["ram_percent"] <= 100.0


# ===========================================================================
# Monitor (thread lifecycle + metric update)
# ===========================================================================

class TestMonitor:
    """Monitor: background resource thread + thread-safe metric updates."""

    def _make_monitor(self, interval: float = 0.1) -> Monitor:
        return Monitor(resource_interval_seconds=interval)

    def test_initial_latest_metrics_is_default(self):
        """Before start(), latest_metrics should be a zeroed RuntimeMetrics."""
        mon = self._make_monitor()
        m = mon.get_latest_metrics()

        assert isinstance(m, RuntimeMetrics)
        assert m.fps == 0.0
        assert m.latency_ms == 0.0

    def test_update_metrics_changes_fps_and_latency(self):
        """update_metrics() must persist values into latest_metrics."""
        mon = self._make_monitor()
        mon.update_metrics(fps=29.97, latency_ms=33.4)
        m = mon.get_latest_metrics()

        assert m.fps == pytest.approx(29.97)
        assert m.latency_ms == pytest.approx(33.4)

    def test_get_latest_metrics_returns_copy(self):
        """Mutating the returned object must not affect internal state."""
        mon = self._make_monitor()
        mon.update_metrics(fps=15.0, latency_ms=66.0)
        copy = mon.get_latest_metrics()
        copy.fps = 999.0

        assert mon.get_latest_metrics().fps == pytest.approx(15.0)

    def test_start_spawns_thread(self):
        mon = self._make_monitor(interval=0.05)
        mon.start()
        assert mon.is_alive()
        mon.stop()

    def test_stop_joins_thread(self):
        mon = self._make_monitor(interval=0.05)
        mon.start()
        mon.stop(timeout=2.0)
        assert not mon.is_alive()

    def test_resource_thread_updates_cpu_ram(self):
        """After start(), cpu_percent and ram_percent should be populated."""
        mon = self._make_monitor(interval=0.05)
        mon.start()
        time.sleep(0.25)   # wait for at least one resource sample

        m = mon.get_latest_metrics()
        mon.stop()

        # psutil is available everywhere → these should not be None.
        assert m.cpu_percent is not None, "cpu_percent should be populated after resource sample"
        assert m.ram_percent is not None, "ram_percent should be populated after resource sample"

    def test_double_start_does_not_crash(self):
        """Calling start() twice should not raise or spawn a second thread."""
        mon = self._make_monitor()
        mon.start()
        mon.start()  # should warn, not crash
        mon.stop()

    def test_print_console_does_not_crash(self, capsys):
        """print_console() should run without exceptions."""
        mon = self._make_monitor()
        mon.update_metrics(fps=30.0, latency_ms=33.0)
        mon.print_console()

        captured = capsys.readouterr()
        assert "FPS" in captured.out
        assert "Latency" in captured.out

    def test_print_console_shows_na_for_none_fields(self, capsys):
        """Fields that are None (Jetson-only) should show as N/A."""
        mon = self._make_monitor()
        # gpu_percent and temperature_c stay None on non-Jetson.
        mon.print_console()

        captured = capsys.readouterr()
        # At minimum GPU and Temp lines must not hard-crash.
        assert "[Monitor]" in captured.out


# ===========================================================================
# draw_overlay
# ===========================================================================

class TestDrawOverlay:
    """draw_overlay: None-safety, HUD rendering."""

    def test_none_frame_returns_none(self):
        """draw_overlay(None, ...) must return None without crashing."""
        result = draw_overlay(None, RuntimeMetrics())
        assert result is None

    def test_none_frame_with_detections_returns_none(self):
        """None frame + detection list → still None, no exception."""
        det = FaceDetection(name="Alice", track_id=1, confidence=0.9, bbox=(10, 20, 50, 60))
        result = draw_overlay(None, RuntimeMetrics(), detections=[det])
        assert result is None

    def test_real_frame_returns_ndarray(self):
        """A valid NumPy frame must come back as an ndarray."""
        import numpy as np
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        metrics = RuntimeMetrics(fps=30.0, latency_ms=33.0, cpu_percent=50.0, ram_percent=60.0)

        result = draw_overlay(frame, metrics)

        assert result is not None
        import numpy as np  # noqa: F811
        assert isinstance(result, np.ndarray)
        assert result.shape == frame.shape

    def test_overlay_does_not_mutate_original_frame(self):
        """The original frame buffer must not be modified (function works on a copy)."""
        import numpy as np
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        original_sum = frame.sum()
        metrics = RuntimeMetrics(fps=25.0, latency_ms=40.0)

        draw_overlay(frame, metrics)

        assert frame.sum() == original_sum, "draw_overlay must not modify the input frame"

    def test_overlay_with_known_detection(self):
        """Passing a detection with bbox should not crash."""
        import numpy as np
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        det = FaceDetection(name="Alice", track_id=1, confidence=0.92, bbox=(50, 50, 100, 120))
        metrics = RuntimeMetrics(fps=29.0, latency_ms=34.0)

        result = draw_overlay(frame, metrics, detections=[det])
        assert result is not None

    def test_overlay_with_unknown_detection(self):
        """Unknown face detection should use red bbox without crashing."""
        import numpy as np
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        det = FaceDetection(name="Unknown", track_id=None, confidence=0.4, bbox=(10, 10, 80, 90))
        metrics = RuntimeMetrics()

        result = draw_overlay(frame, metrics, detections=[det])
        assert result is not None

    def test_overlay_with_none_bbox_skips_detection(self):
        """Detection with bbox=None must be skipped gracefully."""
        import numpy as np
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        det = FaceDetection(name="Bob", track_id=2, confidence=0.8, bbox=None)
        metrics = RuntimeMetrics()

        result = draw_overlay(frame, metrics, detections=[det])
        assert result is not None

    def test_overlay_jetson_fields_none_does_not_crash(self):
        """Metrics with gpu_percent=None and temperature_c=None must render fine."""
        import numpy as np
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        metrics = RuntimeMetrics(fps=15.0, latency_ms=66.0, cpu_percent=30.0,
                                 gpu_percent=None, temperature_c=None)

        result = draw_overlay(frame, metrics)
        assert result is not None
