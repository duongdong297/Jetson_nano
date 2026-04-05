# face-recognition-deploy

Production deployment pipeline for face recognition models — từ PyTorch sang ONNX và biên dịch TensorRT engine nhắm target **Jetson Nano (JetPack 5.x, ARM64)**.

---

## Mục tiêu

| Task | Mô tả |
|---|---|
| **ONNX Export** | Chuyển đổi mô hình PyTorch `.pt` sang định dạng trung gian ONNX |
| **TensorRT Compile** | Biên dịch ONNX sang TensorRT `.engine` tối ưu cho Jetson Nano |
| **Inference** | Chạy nhận diện khuôn mặt trên Jetson Nano bằng TensorRT Runtime |

---

## Cấu trúc thư mục

```
face-recognition-deploy/
├── src/
│   ├── export/
│   │   ├── export_onnx.py        # PyTorch → ONNX
│   │   └── verify_onnx.py        # Kiểm tra ONNX + so sánh output
│   ├── tensorrt/
│   │   ├── build_engine.py       # ONNX → TensorRT engine (Jetson Nano)
│   │   ├── calibrate.py          # INT8 calibration (tuỳ chọn)
│   │   └── utils.py              # Load engine, quản lý buffer
│   ├── inference/
│   │   ├── infer_trt.py          # Chạy inference bằng TensorRT
│   │   └── preprocess.py         # Resize, normalize ảnh đầu vào
│   └── common/
│       ├── config.py             # Đọc configs/deploy.yaml
│       └── logger.py             # Logger dùng chung
├── models/
│   ├── original/                 # Đặt model PyTorch vào đây (.pt)
│   ├── onnx/                     # ONNX model sinh ra sau export
│   └── engine/                   # TensorRT engine sinh ra sau build
├── scripts/
│   ├── export.sh                 # Chạy export + verify ONNX
│   ├── build_engine.sh           # Build TensorRT engine
│   ├── run_infer.sh              # Chạy inference
│   └── deploy_to_jetson.sh       # Deploy engine lên Jetson qua SSH
├── configs/
│   └── deploy.yaml               # Config: precision, DLA, workspace...
├── requirements.txt              # Dependencies (dev + TensorRT + Jetson; có marker theo platform)
└── Dockerfile                    # L4T base image (ARM64)
```

---

## Yêu cầu môi trường

### Máy dev (x86 — để export ONNX)
- Python 3.8+
- PyTorch >= 2.0
- ONNX, ONNXRuntime, NumPy, Pillow

```bash
pip install -r requirements.txt
```

### Jetson Nano (để build engine + inference)
- JetPack 5.x (bao gồm sẵn TensorRT, CUDA, cuDNN, PyTorch)
- Không cần cài lại torch từ pip (file `requirements.txt` bỏ qua `torch` trên linux+aarch64)

```bash
pip3 install -r requirements.txt
```

---

## Pipeline đầy đủ

```
models/original/model.pt
        │
        ▼  [Máy dev]
  export_onnx.py  ──────────►  models/onnx/model.onnx
        │
        ▼
  verify_onnx.py  ──────────►  So sánh output PyTorch vs ONNX
        │
        ▼  [Jetson Nano]
  build_engine.py ──────────►  models/engine/model.engine
        │
        ▼
  infer_trt.py    ──────────►  Kết quả nhận diện
```

---

## Hướng dẫn sử dụng

### Bước 1 — Đặt model vào đúng chỗ

```bash
cp /path/to/your/model.pt models/original/model.pt
```

### Bước 2 — Export PyTorch → ONNX (chạy trên máy dev)

```bash
bash scripts/export.sh
```

Script này sẽ:
- Chạy `export_onnx.py` → sinh `models/onnx/model.onnx`
- Chạy `verify_onnx.py` → kiểm tra ONNX hợp lệ và so sánh output

### Bước 3 — Build TensorRT engine (chạy trên Jetson Nano)

```bash
bash scripts/build_engine.sh
```

Engine được lưu tại `models/engine/model.engine`.

> **Lưu ý:** TensorRT engine phụ thuộc phần cứng. Engine build trên Jetson Nano **chỉ chạy được trên Jetson Nano**, không dùng được trên máy x86.

### Bước 4 — Deploy lên Jetson Nano (tuỳ chọn — nếu build engine trên máy dev)

```bash
export JETSON_USER=nvidia
export JETSON_IP=192.168.1.100
bash scripts/deploy_to_jetson.sh
```

### Bước 5 — Chạy inference

```bash
bash scripts/run_infer.sh data/sample.jpg
```

hoặc trực tiếp:

```bash
python src/inference/infer_trt.py data/sample.jpg
```

---

## Cấu hình (configs/deploy.yaml)

```yaml
model:
  input_size: [1, 3, 224, 224]
  precision: fp16        # fp32 | fp16 | int8
  batch_size: 1

jetson:
  dla_core: -1           # -1 = GPU | 0 = DLA core 0
  gpu_fallback: true     # fallback sang GPU nếu DLA không hỗ trợ op
  workspace_mb: 256      # giới hạn workspace TensorRT (RAM 4GB shared)
```

### Lựa chọn precision

| Precision | Tốc độ | Độ chính xác | Ghi chú |
|---|---|---|---|
| `fp32` | Chậm nhất | Cao nhất | Dùng để debug |
| `fp16` | ⚡ Nhanh | Gần như fp32 | **Khuyến nghị cho Jetson Nano** |
| `int8` | ⚡⚡ Nhanh nhất | Giảm nhẹ | Cần ảnh calibration |

### INT8 Calibration

Khi dùng `precision: int8`, cần chuẩn bị ảnh calibration:

```bash
mkdir -p data/calibration
# Copy ~100-500 ảnh đại diện vào data/calibration/
cp /path/to/sample/images/*.jpg data/calibration/
```

Sau đó build engine bình thường — calibrator sẽ tự động chạy.

---

## Docker (Jetson Nano)

```bash
# Build image (chạy trên Jetson Nano)
docker build -t face-recog-deploy .

# Chạy container
docker run --runtime nvidia --rm -v $(pwd)/models:/app/models face-recog-deploy \
    python src/inference/infer_trt.py data/sample.jpg
```

---

## Troubleshooting

**Engine build rất chậm trên Jetson Nano?**
> Bình thường — TensorRT cần tối ưu hoá layer, có thể mất 5–15 phút lần đầu. Các lần sau dùng engine đã build sẵn.

**Lỗi `out of memory` khi build engine?**
> Giảm `workspace_mb` trong `deploy.yaml` xuống `128` hoặc `64`.

**Outputs differ khi verify ONNX?**
> Kiểm tra lại `opset_version` trong `export_onnx.py`. Thử tăng lên `opset_version=13`.

**Deploy lên Jetson bị lỗi permission?**
> Chạy `chmod +x scripts/deploy_to_jetson.sh` trước.

---

## Dependencies chính

| Package | Phiên bản | Môi trường |
|---|---|---|
| torch | >= 2.0.0 | Dev (x86) |
| onnx | >= 1.14.0 | Dev + Jetson |
| onnxruntime-gpu | >= 1.16.0 | Dev + Jetson |
| tensorrt | >= 8.6.0 | Jetson (via JetPack) |
| pycuda | >= 2022.1 | Jetson |
| Pillow | >= 9.0.0 | Dev + Jetson |
