#!/usr/bin/env python3
"""
=======================
Test LIVE camera cho module monitoring .

Mở camera laptop, chạy FPSMeter + Monitor + draw_overlay theo thời gian thực.
Không dùng model AI thật — chỉ test phần monitoring và overlay.

Cách chạy
---------
    # Đứng trong thư mục face_attendance_system/
    python test_monitorlaptop.py

    # Chỉ định camera khác (mặc định 0)
    python test_monitorlaptop.py --camera 1

    # Tắt overlay để xem frame thuần
    python test_monitorlaptop.py --no-overlay

Phím tắt khi đang chạy
-----------------------
    Q hoặc ESC  — thoát
    S           — chụp screenshot (lưu vào thư mục hiện tại)
    D           — bật/tắt mock detection (bbox giả)
    H           — bật/tắt HUD overlay
    C           — in metrics ra console
    R           — reset FPSMeter

Yêu cầu
-------
    pip install psutil opencv-python numpy
"""

from __future__ import annotations

import sys
import os
import time
import argparse
import threading

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Live camera test — Person B monitoring")
parser.add_argument("--camera",     type=int, default=0,    help="Camera index (mặc định: 0)")
parser.add_argument("--no-overlay", action="store_true",    help="Tắt overlay HUD")
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------
print("Đang import modules...", end=" ", flush=True)
try:
    import cv2
    import numpy as np
    from databaselogic.app.core.types import FaceDetection, RuntimeMetrics
    from src.monitoring.metrics import FPSMeter, ResourceStats
    from src.monitoring.monitor import Monitor
    from src.monitoring.overlay import draw_overlay
    print("OK")
except ImportError as e:
    print(f"\nLỗi import: {e}")
    print("Cài đặt: pip install psutil opencv-python numpy")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Mock detection generator
# tạo 1-2 bbox giả di chuyển qua lại trên frame
# ---------------------------------------------------------------------------

class MockDetectionGenerator:
    """Tạo FaceDetection giả để test overlay mà không cần model AI."""

    def __init__(self, frame_w: int = 640, frame_h: int = 480) -> None:
        self.frame_w = frame_w
        self.frame_h = frame_h
        self._t = 0.0

    def update(self, dt: float) -> list[FaceDetection]:
        """Trả detection giả di chuyển theo thời gian."""
        self._t += dt
        detections: list[FaceDetection] = []

        # Alice — di chuyển ngang từ trái sang phải
        x = int(50 + (self.frame_w - 200) * (0.5 + 0.5 * __import__('math').sin(self._t * 0.8)))
        y = int(self.frame_h * 0.2)
        detections.append(FaceDetection(
            name="Alice (mock)",
            track_id=1,
            confidence=round(0.85 + 0.1 * __import__('math').sin(self._t), 2),
            bbox=(x, y, 120, 140),
        ))

        # Unknown — xuất hiện mỗi 3 giây trong 1 giây
        if int(self._t) % 3 == 0:
            detections.append(FaceDetection(
                name="Unknown",
                track_id=None,
                confidence=0.35,
                bbox=(self.frame_w - 180, int(self.frame_h * 0.5), 100, 120),
            ))

        return detections


# ---------------------------------------------------------------------------
# Overlay tùy chỉnh thêm: phím tắt + thông tin
# ---------------------------------------------------------------------------

def draw_keybindings(frame: np.ndarray) -> np.ndarray:
    """Vẽ bảng phím tắt ở góc dưới trái."""
    lines = [
        "Q/ESC: thoat   S: screenshot",
        "D: mock bbox   H: an/hien HUD",
        "C: console     R: reset FPS",
    ]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = 0.38, 1
    pad = 6
    line_h = 16
    panel_h = line_h * len(lines) + pad * 2
    panel_w = 280
    y0 = frame.shape[0] - panel_h - 4

    overlay = frame.copy()
    cv2.rectangle(overlay, (4, y0), (4 + panel_w, y0 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, dst=frame)

    for i, line in enumerate(lines):
        y = y0 + pad + (i + 1) * line_h - 2
        cv2.putText(frame, line, (10, y), font, scale, (200, 200, 200), thick, cv2.LINE_AA)

    return frame


def draw_status_bar(frame: np.ndarray, show_overlay: bool, show_detection: bool) -> np.ndarray:
    """Vẽ status bar nhỏ ở góc trên phải."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    status = f"HUD:{'ON' if show_overlay else 'OFF'}  BBOX:{'ON' if show_detection else 'OFF'}"
    color = (0, 255, 0) if show_overlay else (80, 80, 80)
    cv2.putText(frame, status, (frame.shape[1] - 230, 20),
                font, 0.45, color, 1, cv2.LINE_AA)
    return frame


# ---------------------------------------------------------------------------
# Main camera loop
# ---------------------------------------------------------------------------

def main() -> None:
    print(f"\n{'='*52}")
    print("  CAMERA TEST — Person B Monitoring")
    print(f"{'='*52}")
    print(f"  Camera index : {args.camera}")
    print(f"  Overlay      : {'TẮT' if args.no_overlay else 'BẬT'}")
    print(f"  Nhấn Q hoặc ESC để thoát")
    print(f"{'='*52}\n")

    # -- Khởi động Monitor thread
    monitor = Monitor(resource_interval_seconds=2.0)
    monitor.start()
    print("Monitor thread: started")

    # -- Khởi động FPSMeter
    fps_meter = FPSMeter(window_size=30)
    print("FPSMeter: ready")

    # -- Mở camera
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"\nKhông mở được camera index={args.camera}")
        print("Thử: python test_camera_person_b.py --camera 1")
        monitor.stop()
        sys.exit(1)

    # Lấy độ phân giải thực tế
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera: {W}x{H} @ index={args.camera}\n")

    mock_gen   = MockDetectionGenerator(frame_w=W, frame_h=H)
    show_hud   = not args.no_overlay
    show_mock  = True      # mock detection bbox
    frame_id   = 0
    screenshot_count = 0
    t_prev     = time.monotonic()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Không đọc được frame — thử lại...")
                time.sleep(0.05)
                continue

            t_now    = time.monotonic()
            dt       = max(t_now - t_prev, 1e-9)
            t_prev   = t_now

            # -- Tính FPS + latency
            fps, latency_ms = fps_meter.update(dt)
            monitor.update_metrics(fps=fps, latency_ms=latency_ms)

            # -- Mock detections
            detections = mock_gen.update(dt) if show_mock else []

            # -- Draw overlay
            metrics = monitor.get_latest_metrics()
            if show_hud:
                display = draw_overlay(frame, metrics, detections=detections)
                if display is None:
                    display = frame
            else:
                display = frame.copy()

            # -- Thêm keybinding hint + status bar
            display = draw_keybindings(display)
            display = draw_status_bar(display, show_hud, show_mock)

            cv2.imshow("Person B Camera Test", display)

            # -- Xử lý phím
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), ord('Q'), 27):          # Q hoặc ESC
                print("\nNgười dùng thoát.")
                break

            elif key in (ord('s'), ord('S')):             # S — screenshot
                screenshot_count += 1
                fname = f"screenshot_{screenshot_count:03d}.png"
                cv2.imwrite(fname, display)
                print(f"Screenshot: {fname}")

            elif key in (ord('d'), ord('D')):             # D — toggle mock detection
                show_mock = not show_mock
                print(f"Mock detection: {'BẬT' if show_mock else 'TẮT'}")

            elif key in (ord('h'), ord('H')):             # H — toggle HUD
                show_hud = not show_hud
                print(f"HUD overlay: {'BẬT' if show_hud else 'TẮT'}")

            elif key in (ord('c'), ord('C')):             # C — in ra console
                monitor.print_console()

            elif key in (ord('r'), ord('R')):             # R — reset FPSMeter
                fps_meter.reset()
                print("FPSMeter: reset")

            frame_id += 1

    except KeyboardInterrupt:
        print("\nCtrl-C — đang tắt...")

    finally:
        print("\nDọn dẹp tài nguyên...")
        monitor.stop()
        cap.release()
        cv2.destroyAllWindows()

        # -- In tóm tắt
        m = monitor.get_latest_metrics()
        print(f"\n{'='*52}")
        print("  Tóm tắt phiên test")
        print(f"{'='*52}")
        print(f"  Tổng frame  : {frame_id}")
        print(f"  FPS cuối    : {m.fps:.1f}")
        print(f"  Latency     : {m.latency_ms:.1f} ms")
        print(f"  CPU         : {m.cpu_percent}%")
        print(f"  RAM         : {m.ram_percent}%")
        print(f"  GPU         : {m.gpu_percent}  (Jetson only)")
        print(f"  Temp        : {m.temperature_c}°C  (Jetson only)")
        print(f"  Screenshots : {screenshot_count}")
        print(f"{'='*52}")
        print("  Monitoring module OK!")


if __name__ == "__main__":
    main()
