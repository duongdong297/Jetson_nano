# Nhận Diện Khuôn Mặt — Pipeline Tối Ưu Hóa Mô Hình Edge AI

> Pipeline tối ưu hóa mô hình PyTorch nhận diện khuôn mặt để triển khai trên **NVIDIA Jetson Nano**.  
> Bao gồm **pruning → quantization (PTQ / QAT)** theo cấu trúc module rõ ràng, sẵn sàng xuất ONNX.

---

## Mục Lục

- [Cấu Trúc Project](#cấu-trúc-project)
- [Yêu Cầu Cài Đặt](#yêu-cầu-cài-đặt)
- [Tổng Quan Pipeline](#tổng-quan-pipeline)
- [Giai Đoạn 1 — Pruning](#giai-đoạn-1--pruning)
- [Giai Đoạn 2 — Quantization](#giai-đoạn-2--quantization)
  - [PTQ (Post-Training Quantization)](#ptq-post-training-quantization)
  - [QAT (Quantization-Aware Training)](#qat-quantization-aware-training)
  - [Calibration (Hiệu Chỉnh INT8)](#calibration-hiệu-chỉnh-int8)
- [Tham Chiếu Cấu Hình](#tham-chiếu-cấu-hình)
- [Kết Quả Dự Kiến](#kết-quả-dự-kiến)
- [Xuất ONNX (Bước Tiếp Theo)](#xuất-onnx-bước-tiếp-theo)

---

## Cấu Trúc Project

```
face-recognition-edge/
├── README.md
├── configs/
│   ├── pruning.yaml          # Tham số pruning và đường dẫn file
│   └── quantization.yaml     # Chế độ quantization, backend và đường dẫn
└── src/
    ├── pruning/
    │   ├── prune.py          # Pipeline pruning L1 unstructured
    │   └── utils.py          # count_parameters(), measure_sparsity()
    └── quantization/
        ├── ptq.py            # Post-training quantization FP16 / INT8 động
        ├── qat.py            # Pipeline quantization-aware training
        └── calibrate.py      # Thu thập phạm vi kích hoạt cho INT8 tĩnh
```

---

## Yêu Cầu Cài Đặt

```bash
pip install torch torchvision pyyaml
```

| Thư viện     | Phiên bản kiểm thử |
|--------------|--------------------|
| Python       | 3.10+              |
| PyTorch      | 2.0+               |
| torchvision  | 0.15+              |
| PyYAML       | 6.0+               |

> **Lưu ý Jetson Nano:** Sử dụng wheel chính thức `torch-2.x+jetpack` từ PyPI index của NVIDIA. Backend `fbgemm` dùng cho quantization tương thích với TensorRT engine FP16/INT8.

---

## Tổng Quan Pipeline

```
Mô hình FP32 đã huấn luyện (.pth)
        │
        ▼
┌──────────────────────┐
│   Giai đoạn 1        │  src/pruning/prune.py
│   PRUNING            │  Loại bỏ 30% trọng số Conv2d (L1 unstructured)
└────────┬─────────────┘
         │  mô hình sau pruning (.pth)
         ▼
┌──────────────────────┐
│   Giai đoạn 2        │  src/quantization/
│   QUANTIZATION       │  PTQ (FP16 / INT8)  hoặc  QAT (tinh chỉnh fake-quant)
└────────┬─────────────┘
         │  mô hình sau quantization (.pth)
         ▼
    Xuất ONNX → TensorRT (triển khai trên Jetson Nano)
```

Mỗi giai đoạn chạy độc lập và được cấu hình qua file YAML riêng.

---

## Giai Đoạn 1 — Pruning

**File:** `src/pruning/prune.py`  
**Config:** `configs/pruning.yaml`

```bash
python src/pruning/prune.py
# hoặc chỉ định rõ đường dẫn config:
python src/pruning/prune.py configs/pruning.yaml
```

### Cách hoạt động

Áp dụng **L1 unstructured pruning** lên toàn bộ layer `Conv2d` trong mô hình:

1. Xếp hạng từng trọng số theo giá trị tuyệt đối.
2. Đặt về 0 phần dưới `pruning_amount` (mặc định **30%**).
3. Gọi `prune.remove()` để cố định các số 0 — không còn hook reparameterization.
4. In thống kê sparsity và số lượng tham số trước/sau.
5. Lưu mô hình đã pruning.

### Các hàm chính

| Hàm | Mô tả |
|---|---|
| `load_model(path)` | Tải mô hình `.pth` đầy đủ → CPU, chế độ eval |
| `apply_pruning(model, amount)` | Pruning L1 unstructured toàn bộ Conv2d |
| `save_model(model, path)` | Lưu mô hình đã pruning |
| `count_parameters(model)` | Tổng số tham số vô hướng |
| `measure_sparsity(model)` | Tỉ lệ trọng số bằng 0 trên toàn mô hình |

### Cấu hình (`configs/pruning.yaml`)

```yaml
pruning_amount: 0.3          # 30% trọng số Conv2d bị loại bỏ
model_path:  models/face_recognition.pth
output_path: models/face_recognition_pruned.pth
```

| `pruning_amount` | Mức độ ảnh hưởng |
|---|---|
| `0.2` | Pruning nhẹ — hầu như không mất độ chính xác |
| `0.3` | Cân bằng ← **mặc định** |
| `0.5` | Pruning mạnh — nên tinh chỉnh lại sau |

### Kết quả mẫu

```
[Trước pruning]  Tổng tham số: 27,971,176 | Sparsity: 0.00%
[Đang áp dụng L1 unstructured pruning ...]
  [pruned] layer1.conv1  (Conv2d, out_channels=64)
  ...
[Sau pruning]   Tham số khác 0: 19,590,155 | Sparsity: 29.97%
[save_model] Đã lưu mô hình tại 'models/face_recognition_pruned.pth'
```

---

## Giai Đoạn 2 — Quantization

**Config:** `configs/quantization.yaml`  
Chuyển đổi giữa các chế độ bằng cách đặt `mode: ptq` hoặc `mode: qat`.

---

### PTQ (Post-Training Quantization)

**File:** `src/quantization/ptq.py`  
Không cần huấn luyện lại. Cách nhanh nhất để giảm kích thước mô hình.

```bash
# Đặt mode: ptq trong quantization.yaml, sau đó chạy:
python src/quantization/ptq.py
python src/quantization/ptq.py configs/quantization.yaml
```

**Ba tùy chọn `ptq_mode`:**

| Chế độ | Cách hoạt động | Giảm kích thước | Dùng khi |
|---|---|---|---|
| `fp16` | Chuyển toàn bộ tensor sang float16 | ~50% | Không chấp nhận mất độ chính xác |
| `int8` | INT8 động trên `nn.Linear` | ~75% | Cần độ trễ thấp nhất CPU/TensorRT |
| `both` | FP16 rồi INT8 động | ~75–80% | Nén tối đa |

> **Tại sao Conv2d không dùng dynamic INT8:** Backend CPU động của PyTorch chỉ hỗ trợ `nn.Linear` và `nn.LSTM`. Dùng `calibrate.py` để thực hiện INT8 tĩnh cho Conv2d.

---

### QAT (Quantization-Aware Training)

**File:** `src/quantization/qat.py`  
Mô phỏng nhiễu lượng tử INT8 trong quá trình tinh chỉnh. Phục hồi độ chính xác bị mất sau pruning.

```bash
# Đặt mode: qat trong quantization.yaml, sau đó chạy:
python src/quantization/qat.py
python src/quantization/qat.py configs/quantization.yaml
```

**Quy trình hoạt động:**

```
Mô hình FP32 sau pruning
      │
      ▼  prepare_for_qat()
  Chèn node fake-quantize (cắt và làm tròn kích hoạt mỗi lần forward)
      │
      ▼  run_qat_loop()
  Tinh chỉnh với dữ liệu thực (hoặc dummy)
  → epoch > freeze_bn_epoch:       đóng băng thống kê BatchNorm
  → epoch > freeze_observer_epoch: đóng băng phạm vi min/max kích hoạt
      │
      ▼  convert_qat_model()
  Mô hình INT8 thực sự (số học nguyên thực sự)
```

**Các mốc lịch trình QAT** (quan trọng để giữ độ chính xác):

| Mốc | Epoch mặc định | Mục đích |
|---|---|---|
| Đóng băng BN stats | Sau epoch 1 | Ngăn BN trôi dạt ở giai đoạn cuối huấn luyện |
| Đóng băng observer | Sau epoch 2 | Khóa phạm vi kích hoạt trước khi cập nhật trọng số cuối |

> Trong triển khai thực tế, thay `make_dummy_loader()` bằng DataLoader thực của bạn và dùng hàm loss phù hợp (ví dụ ArcFace, CosFace).

---

### Calibration (Hiệu Chỉnh INT8)

**File:** `src/quantization/calibrate.py`  
Dùng trong luồng PTQ tĩnh để tính toán phạm vi kích hoạt mà không cần tinh chỉnh.

```python
from src.quantization.calibrate import calibrate_model, make_dummy_calibration_loader

prepared = torch.quantization.prepare(model)
loader   = make_dummy_calibration_loader(num_samples=128, input_shape=(3, 112, 112))
int8     = calibrate_model(prepared, loader, num_batches=32)
```

**Các hàm chính:**

| Hàm | Mô tả |
|---|---|
| `make_dummy_calibration_loader(...)` | Dữ liệu calibration tổng hợp (thay bằng ảnh thực trong production) |
| `collect_activation_ranges(model, loader)` | Chạy forward pass để điền buffer observer |
| `calibrate_model(prepared, loader)` | Pipeline đầy đủ: calibrate → convert |
| `print_observer_ranges(model)` | Chẩn đoán: in min/max từng layer trước khi convert |

> Chất lượng calibration phụ thuộc hoàn toàn vào tính đại diện của dữ liệu. Dùng 128–256 ảnh khuôn mặt thực từ tập huấn luyện để đạt độ chính xác INT8 tốt nhất.

---

## Tham Chiếu Cấu Hình

### `configs/pruning.yaml`

| Khóa | Kiểu | Mô tả |
|---|---|---|
| `pruning_amount` | float `[0,1]` | Tỉ lệ trọng số Conv2d bị loại bỏ |
| `model_path` | string | Đường dẫn mô hình FP32 đầu vào |
| `output_path` | string | Đường dẫn lưu mô hình sau pruning |

### `configs/quantization.yaml`

| Khóa | Kiểu | Mô tả |
|---|---|---|
| `mode` | `ptq` \| `qat` | Pipeline nào sẽ chạy |
| `backend` | `fbgemm` \| `qnnpack` | Backend quantization (`fbgemm` cho Jetson/TensorRT) |
| `model_path` | string | Đường dẫn mô hình sau pruning |
| `output_path` | string | Đường dẫn lưu mô hình sau quantization |
| `ptq_mode` | `fp16` \| `int8` \| `both` | Chiến lược PTQ (chỉ dùng khi PTQ) |
| `qat_epochs` | int | Số epoch tinh chỉnh (chỉ dùng khi QAT) |
| `qat_lr` | float | Learning rate cho QAT |
| `input_shape` | `[C, H, W]` | Kích thước đầu vào mô hình |
| `num_classes` | int | Số lớp đầu ra hoặc chiều embedding |
| `fuse_patterns` | list \| null | Các nhóm Conv+BN+ReLU cần fusion |
| `calibration_batches` | int | Số batch cho calibration INT8 tĩnh |

---

## Kết Quả Dự Kiến

Kết quả điển hình trên mô hình nhận diện khuôn mặt dựa trên ResNet (ví dụ ArcFace R50):

| Giai đoạn | Kích thước mô hình | Sparsity | Ghi chú |
|---|---|---|---|
| FP32 gốc | ~100 MB | 0% | Điểm khởi đầu |
| Sau pruning (30%) | ~100 MB | ~30% | Số 0 trong trọng số, kích thước file chưa giảm |
| PTQ FP16 | ~50 MB | — | Không mất độ chính xác |
| PTQ INT8 (động) | ~25 MB | — | Thường giảm <0.5% độ chính xác |
| QAT INT8 | ~25 MB | — | Phục hồi khoảng cách độ chính xác so với PTQ |

---

## Xuất ONNX (Bước Tiếp Theo)

Sau khi quantization, xuất sang ONNX để chuyển đổi TensorRT trên Jetson Nano:

```python
import torch

model = torch.load("models/face_recognition_quantized.pth")
model.eval()

dummy_input = torch.randn(1, 3, 112, 112)

torch.onnx.export(
    model,
    dummy_input,
    "models/face_recognition.onnx",
    opset_version=13,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
)
```

Sau đó chuyển sang TensorRT trên Jetson Nano:

```bash
trtexec \
  --onnx=models/face_recognition.onnx \
  --saveEngine=models/face_recognition.trt \
  --fp16
```
