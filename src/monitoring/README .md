# 📊 Monitoring & Interface Module

> **Face Attendance System** — `app/monitoring/`

Module đo lường hiệu năng real-time (FPS, latency, CPU/GPU/RAM/Nhiệt độ) và hiển thị kết quả lên frame OpenCV hoặc console. Không can thiệp vào luồng inference chính.

---

## 📁 Cấu trúc

```
app/monitoring/
├── metrics.py      # FPSMeter + ResourceStats
├── monitor.py      # Monitor orchestrator (thread-safe)
└── overlay.py      # draw_overlay() HUD lên frame

app/core/
└── types.py        # RuntimeMetrics dataclass (shared)

tests/
└── test_monitor.py # 16 test cases
```

---

## ⚡ Quick Start

```python
from app.monitoring.metrics import FPSMeter, ResourceStats
from app.monitoring.monitor import Monitor
from app.monitoring.overlay import draw_overlay
from app.core.types import RuntimeMetrics
```

### Đo FPS từ pipeline

```python
import time
meter = FPSMeter(window_size=30)

# Trong vòng lặp inference:
t0 = time.perf_counter()
# ... xử lý frame ...
latency = time.perf_counter() - t0

fps, latency_ms = meter.update(latency)
```

### Dùng Monitor (khuyến nghị)

```python
monitor = Monitor(resource_interval_seconds=2.0)
monitor.start()

# Pipeline thread gọi sau mỗi frame:
monitor.update_metrics(fps=fps, latency_ms=latency_ms)

# Lấy snapshot bất kỳ lúc nào:
metrics = monitor.get_latest_metrics()
monitor.print_console()

# Dừng khi kết thúc:
monitor.stop()
```

### Vẽ overlay lên frame

```python
frame = draw_overlay(frame, metrics)  # trả về None nếu frame is None
cv2.imshow("Attendance", frame)
```

---

## 📦 Shared Type

```python
@dataclass
class RuntimeMetrics:
    fps:           float        = 0.0
    latency_ms:    float        = 0.0
    cpu_percent:   float | None = None
    gpu_percent:   float | None = None   # Jetson only
    ram_percent:   float | None = None
    temperature_c: float | None = None   # Jetson only
```

Import từ: `from app.core.types import RuntimeMetrics`

---

## 🔧 API Reference

### `FPSMeter`

| Method | Tham số | Return | Ghi chú |
|--------|---------|--------|---------|
| `__init__` | `window_size=30` | — | Sliding window size |
| `update` | `latency_seconds: float` | `(fps, latency_ms)` | An toàn với latency=0 |
| `reset` | — | `None` | Xóa toàn bộ history |

### `ResourceStats`

| Method | Return |
|--------|--------|
| `get_stats()` | `dict` với 4 key: `cpu_percent`, `gpu_percent`, `ram_percent`, `temperature_c` |

### `Monitor`

| Method | Mô tả |
|--------|-------|
| `start()` | Khởi động background resource thread |
| `stop()` | Dừng thread an toàn (join với timeout) |
| `update_metrics(fps, latency_ms)` | Gọi từ pipeline thread sau mỗi frame |
| `update_resources()` | Tự gọi bởi background thread |
| `get_latest_metrics()` | Trả về bản sao `RuntimeMetrics` |
| `print_console()` | In 1 dòng: FPS \| Latency \| CPU \| GPU \| RAM \| Temp |

### `draw_overlay`

```python
draw_overlay(frame: np.ndarray | None, metrics: RuntimeMetrics) -> np.ndarray | None
```

Vẽ HUD 6 chỉ số lên góc trái trên của frame. Trả về `None` nếu input là `None`.

---

## 🖥️ Hỗ trợ platform

| Tính năng | Laptop (Windows/Linux) | NVIDIA Jetson |
|-----------|------------------------|---------------|
| FPS / Latency | ✅ | ✅ |
| CPU % | ✅ | ✅ |
| RAM % | ✅ | ✅ |
| GPU % | ❌ `None` | ✅ (jtop) |
| Temperature | ❌ `None` | ✅ (jtop) |

> Không có `jtop` → module vẫn chạy bình thường, các field Jetson hiển thị `N/A`.

---

## 🧵 Thread Safety

```
Pipeline Thread          Background Thread
      │                        │
      ▼                        ▼
update_metrics()        update_resources()
      │                        │
      └──────── Lock ──────────┘
                  │
            latest_metrics
```

- Mọi truy cập `latest_metrics` được bảo vệ bởi `threading.Lock()`.
- Background thread chạy với `daemon=True` — tự kết thúc khi process exit.
- `get_latest_metrics()` trả về **bản sao** — mutation bên ngoài không ảnh hưởng internal state.

---

## 🧪 Chạy tests

```bash
# Từ project root
python -m pytest tests/test_monitor.py -v
```

**Kết quả:**

```
tests/test_monitor.py::TestFPSMeter::test_single_frame_returns_valid_fps_and_latency   PASSED
tests/test_monitor.py::TestFPSMeter::test_zero_latency_does_not_raise                 PASSED
tests/test_monitor.py::TestFPSMeter::test_moving_average_smooths_fps                  PASSED
tests/test_monitor.py::TestFPSMeter::test_window_fills_and_forgets_old_frames         PASSED
tests/test_monitor.py::TestFPSMeter::test_reset_clears_history                        PASSED
tests/test_monitor.py::TestDrawOverlay::test_none_frame_returns_none                  PASSED
tests/test_monitor.py::TestDrawOverlay::test_valid_frame_returns_ndarray              PASSED
tests/test_monitor.py::TestDrawOverlay::test_overlay_modifies_frame_in_place          PASSED
tests/test_monitor.py::TestResourceStats::test_get_stats_returns_dict_with_all_keys  PASSED
tests/test_monitor.py::TestResourceStats::test_cpu_percent_is_float_or_none          PASSED
tests/test_monitor.py::TestResourceStats::test_ram_percent_is_float_or_none          PASSED
tests/test_monitor.py::TestResourceStats::test_gpu_and_temp_are_none_on_non_jetson   PASSED
tests/test_monitor.py::TestResourceStats::test_get_stats_does_not_raise              PASSED
tests/test_monitor.py::TestMonitor::test_start_stop_lifecycle                        PASSED
tests/test_monitor.py::TestMonitor::test_update_metrics_reflects_in_get_latest       PASSED
tests/test_monitor.py::TestMonitor::test_get_latest_metrics_returns_copy             PASSED

16 passed in 1.11s
```

---

## 📥 Dependencies

```txt
psutil                    # CPU & RAM — mọi platform
opencv-python-headless    # cv2.putText cho overlay
jetson-stats              # GPU & Temp — Jetson only (optional)
pytest                    # test runner
```

Cài đặt:

```bash
pip install psutil opencv-python-headless pytest

# Chỉ trên Jetson:
sudo pip install jetson-stats
```

---

## ⚠️ Quy tắc phạm vi

Module này **chỉ** được phép sửa:

```
app/monitoring/metrics.py
app/monitoring/monitor.py
app/monitoring/overlay.py
tests/test_monitor.py
```

**Không** sửa: `app/main.py`, `app/core/pipeline.py`, `app/backend/`

---

*Monitoring & Interface Module — Face Attendance System*
