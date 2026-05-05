# app/monitoring/ — Monitoring & Interface Module

## Mục lục

1. [Tổng quan](#1-tổng-quan)
2. [Cấu trúc file](#2-cấu-trúc-file)
3. [Cài đặt](#3-cài-đặt)
4. [API Reference](#4-api-reference)
   - [metrics.py — FPSMeter](#41-fpsmeter)
   - [metrics.py — ResourceStats](#42-resourcestats)
   - [monitor.py — Monitor](#43-monitor)
   - [overlay.py — draw_overlay](#44-draw_overlay)
5. [Tích hợp vào pipeline](#5-tích-hợp-vào-pipeline)
6. [Chạy tests](#6-chạy-tests)
7. [Hành vi trên Jetson vs laptop thường](#7-hành-vi-trên-jetson-vs-laptop-thường)
8. [Thiết kế & quyết định kỹ thuật](#8-thiết-kế--quyết-định-kỹ-thuật)

---

## 1. Tổng quan

Module này chịu trách nhiệm:

- Đo FPS và latency của pipeline inference theo thời gian thực.
- Thu thập tài nguyên hệ thống: CPU, RAM (cross-platform), GPU và nhiệt độ (Jetson only).
- Render overlay lên OpenCV frame với thông tin metrics.
- Cung cấp `Monitor` thread-safe để pipeline đẩy số liệu vào mà không bị block.

**Shared contract:** Module chỉ import từ `app.core.types` (`RuntimeMetrics`, `FaceDetection`). Không import từ `app.backend`.

---

## 2. Cấu trúc file

```
app/monitoring/
├── __init__.py
├── metrics.py      # FPSMeter, ResourceStats
├── monitor.py      # Monitor (background thread + lock)
└── overlay.py      # draw_overlay() cho OpenCV frame

tests/
└── test_monitor.py # 9 unit tests, tất cả PASS
```

---

## 3. Cài đặt

```bash
# Bắt buộc (cross-platform)
pip install psutil opencv-python numpy pytest

# Chỉ cần trên Jetson — bỏ qua trên laptop thường
pip install jetson-stats
```

Nếu không có `jetson-stats`, các field `gpu_percent` và `temperature_c` sẽ là `None`. **Hệ thống vẫn chạy bình thường.**

---

## 4. API Reference

### 4.1 `FPSMeter`

**File:** `app/monitoring/metrics.py`

Đo FPS dùng sliding window moving average để tránh dao động đột ngột.

```python
from app.monitoring.metrics import FPSMeter

meter = FPSMeter(window_size=30)  # default: 30 frames
fps, latency_ms = meter.update(latency_seconds=0.033)
```

#### Constructor

| Tham số | Type | Default | Mô tả |
|---|---|---|---|
| `window_size` | `int` | `30` | Số frame để tính moving average. Phải >= 1. |

#### `update(latency_seconds) -> tuple[float, float]`

| Tham số | Mô tả |
|---|---|
| `latency_seconds` | Thời gian xử lý frame (giây). Giá trị <= 0 được clamp về `1e-9` để tránh chia cho 0. |

**Return:** `(fps, latency_ms)` — cả hai đã `round(..., 2)`.

---

### 4.2 `ResourceStats`

**File:** `app/monitoring/metrics.py`

Thu thập CPU/RAM qua `psutil`; GPU/nhiệt độ qua `jtop` (Jetson only).

```python
from app.monitoring.metrics import ResourceStats

stats = ResourceStats()
data = stats.get_stats()
# {
#   'cpu_percent':   34.2,   # psutil, luôn có
#   'ram_percent':   61.0,   # psutil, luôn có
#   'gpu_percent':   None,   # jtop, chỉ có trên Jetson
#   'temperature_c': None,   # jtop, chỉ có trên Jetson
# }
```

#### `get_stats() -> dict[str, float | None]`

Luôn trả về dict đủ 4 key. Không bao giờ raise exception — lỗi được log ở level `DEBUG` và trả `None`.

| Key | Nguồn | Platform |
|---|---|---|
| `cpu_percent` | `psutil.cpu_percent()` | Tất cả |
| `ram_percent` | `psutil.virtual_memory().percent` | Tất cả |
| `gpu_percent` | `jtop.gpu` | Jetson only |
| `temperature_c` | `jtop.temperature['CPU']` | Jetson only |

---

### 4.3 `Monitor`

**File:** `app/monitoring/monitor.py`

Thread-safe aggregator. Pipeline gọi `update_metrics()` mỗi frame; một background thread riêng lấy CPU/GPU/RAM mỗi `resource_interval_seconds` giây.

```python
from app.monitoring.monitor import Monitor

monitor = Monitor(
    metrics_queue=queues["metrics_queue"],  # hoặc None nếu không cần queue
    resource_interval_seconds=2.0,
)
monitor.start()

# Trong camera loop (pipeline thread):
monitor.update_metrics(fps=29.8, latency_ms=33.5)

# Lấy metrics để vẽ overlay:
metrics = monitor.get_latest_metrics()

monitor.stop()
```

#### Constructor

| Tham số | Type | Default | Mô tả |
|---|---|---|---|
| `metrics_queue` | `queue.Queue \| None` | `None` | Queue để push `RuntimeMetrics` snapshot sau mỗi frame. |
| `resource_interval_seconds` | `float` | `2.0` | Chu kỳ lấy CPU/GPU/RAM/Temp (giây). Tối thiểu 0.1 s. |

#### Methods

| Method | Thread-safe | Mô tả |
|---|---|---|
| `start()` | ✅ | Khởi động background thread. Gọi 2 lần = log warning, không crash. |
| `stop()` | ✅ | Dừng thread, join với timeout. An toàn nếu chưa `start()`. |
| `update_metrics(fps, latency_ms)` | ✅ | Cập nhật FPS/latency từ pipeline. Non-blocking. |
| `update_resources()` | ✅ | Sample CPU/GPU/RAM/Temp thủ công (tự động gọi bởi background thread). |
| `get_latest_metrics()` | ✅ | Trả về **bản copy** `RuntimeMetrics` mới nhất. |
| `print_console()` | ✅ | In metrics ra stdout — dùng cho Jetson headless. |

**Lưu ý quan trọng:**
- Background thread là `daemon=True` → tự chết khi main process exit, không cần cleanup thêm.
- `get_latest_metrics()` trả về copy, không share reference → caller không thể gây race condition.
- Nếu `metrics_queue` đầy, snapshot bị drop silently (`put_nowait`). Monitoring không block inference.

---

### 4.4 `draw_overlay`

**File:** `app/monitoring/overlay.py`

Vẽ HUD metrics lên OpenCV frame.

```python
from app.monitoring.overlay import draw_overlay

frame = draw_overlay(frame, metrics)
```

#### Signature

```python
def draw_overlay(frame, metrics: RuntimeMetrics) -> np.ndarray | None
```

| Tham số | Mô tả |
|---|---|
| `frame` | BGR numpy array `(H, W, 3)`. Nếu `None` → trả về `None` ngay. |
| `metrics` | `RuntimeMetrics` snapshot từ `monitor.get_latest_metrics()`. |

#### Nội dung hiển thị

```
FPS      : 29.9
Latency  : 33.5 ms
CPU      : 34.2%
GPU      : N/A          ← None trên laptop thường
RAM      : 61.0%
Temp     : N/A          ← None trên laptop thường
```

#### Thiết kế overlay

- Góc **top-left**, font `FONT_HERSHEY_SIMPLEX`, `font_scale=0.55`, anti-aliased.
- Nền bán trong suốt bằng `cv2.addWeighted(alpha=0.45)` — không che cứng scene.
- `cv2` được import **lazily** bên trong hàm: nếu không có OpenCV, log warning và trả frame gốc, không crash khi import module.
- Layout constants không hard-code trong logic: `_FONT_SCALE`, `_LINE_HEIGHT`, `_MARGIN_X`, `_BG_ALPHA` đặt ở đầu file để dễ chỉnh.

---

## 5. Tích hợp vào pipeline

> **Dành cho Person A / người viết `pipeline.py`**

```python
import time
from app.monitoring.metrics import FPSMeter
from app.monitoring.monitor  import Monitor
from app.monitoring.overlay  import draw_overlay

# ── Khởi tạo (1 lần) ──────────────────────────────────────────────────────────
fps_meter = FPSMeter(window_size=30)
monitor   = Monitor(
    metrics_queue=queues["metrics_queue"],
    resource_interval_seconds=config.resource_interval_seconds,
)
monitor.start()

# ── Trong camera loop ─────────────────────────────────────────────────────────
t0 = time.perf_counter()

# ... chạy inference, thu detections ...

fps, latency_ms = fps_meter.update(time.perf_counter() - t0)
monitor.update_metrics(fps, latency_ms)

frame = draw_overlay(frame, monitor.get_latest_metrics())

if config.show_window:
    cv2.imshow("Face Attendance", frame)

# ── Shutdown ──────────────────────────────────────────────────────────────────
monitor.stop()
```

**Headless mode** (không có màn hình):

```python
# Thay cv2.imshow bằng:
monitor.print_console()
```

---

## 6. Chạy tests

```bash
# Từ thư mục gốc repo
pytest tests/test_monitor.py -v
```

Kết quả mong đợi:

```
tests/test_monitor.py::TestFPSMeter::test_normal_latency_returns_values   PASSED
tests/test_monitor.py::TestFPSMeter::test_zero_latency_does_not_crash     PASSED
tests/test_monitor.py::TestFPSMeter::test_negative_latency_does_not_crash PASSED
tests/test_monitor.py::TestFPSMeter::test_smoothing_window                PASSED
tests/test_monitor.py::TestFPSMeter::test_invalid_window_size_raises      PASSED
tests/test_monitor.py::TestResourceStats::test_get_stats_returns_required_keys  PASSED
tests/test_monitor.py::TestMonitor::test_get_latest_metrics_returns_runtime_metrics PASSED
tests/test_monitor.py::TestMonitor::test_update_metrics_reflected_in_get  PASSED
tests/test_monitor.py::TestMonitor::test_metrics_queue_receives_snapshot  PASSED

9 passed in 0.XXs
```

Các test dùng `pytest.importorskip("cv2")` → tự skip nếu OpenCV chưa cài, không fail.

---

## 7. Hành vi trên Jetson vs laptop thường

| Tính năng | Laptop / CI | Jetson (có jtop) |
|---|---|---|
| FPS & Latency | ✅ | ✅ |
| CPU % | ✅ | ✅ |
| RAM % | ✅ | ✅ |
| GPU % | `None` | ✅ |
| Temperature | `None` | ✅ |
| `draw_overlay` hiển thị GPU/Temp | `N/A` | Giá trị thật |

Không cần thay đổi code khi chuyển môi trường. Chỉ cần `pip install jetson-stats` trên Jetson.

---

## 8. Thiết kế & quyết định kỹ thuật

**Tại sao dùng `deque(maxlen=N)` cho FPSMeter?**
Moving average trên fixed window giúp FPS hiển thị mượt, không nhảy lên 999 hay về 0 khi có một frame chậm. `deque` tự drop giá trị cũ khi đầy, không cần quản lý thủ công.

**Tại sao clamp latency về `1e-9` thay vì raise?**
Frame đầu tiên hoặc clock anomaly trên Jetson có thể cho `latency <= 0`. Clamp thay vì crash là hành vi đúng cho realtime system.

**Tại sao `Monitor` dùng một lock duy nhất thay vì hai lock riêng?**
`latest_metrics` là một dataclass duy nhất được update bởi hai thread (pipeline: FPS/latency; resource thread: CPU/GPU/RAM/Temp). Một lock duy nhất đơn giản hơn và tránh deadlock. Vì resource thread chỉ chạy mỗi 2 giây, contention là không đáng kể.

**Tại sao `get_latest_metrics()` trả về copy thay vì reference?**
Nếu trả về reference, caller có thể giữ reference đó trong khi thread khác đang update → data race. Copy đảm bảo caller nhận snapshot nhất quán tại thời điểm gọi.

**Tại sao import `cv2` lazy trong `draw_overlay`?**
Cho phép import `app.monitoring.overlay` trong môi trường test hoặc CI không có OpenCV mà không crash. Lỗi chỉ xảy ra khi thực sự gọi hàm với frame thật.

**Tại sao `metrics_queue.put_nowait()` thay vì `put()`?**
`put()` sẽ block pipeline nếu queue đầy. Monitoring là non-critical — drop silently tốt hơn là block inference.
