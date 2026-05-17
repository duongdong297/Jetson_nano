# 🎓 Face Attendance System

Hệ thống điểm danh bằng khuôn mặt sử dụng YOLO + ArcFace, chạy hoàn toàn trên Docker.

---

## 📁 Cấu trúc thư mục

```
face-attendance/
├── app.py              # Giao diện Streamlit (UI)
├── inference.py        # Logic nhận diện (YOLO + ArcFace)
├── database.py         # Lưu trữ embedding (SQLite)
├── requirements.txt    # Thư viện Python
├── Dockerfile          # Build Docker image
└── docker-compose.yml  # Khởi chạy toàn bộ hệ thống
```

---

## ⚙️ Pipeline hoạt động

```
Camera → OpenCV capture → YOLO detect face → Crop face
      → ArcFace embedding → Cosine similarity với SQLite → Trả về tên → Streamlit UI
```

---

## 🚀 Hướng dẫn chạy

### Yêu cầu
- [Docker](https://docs.docker.com/get-docker/) và [Docker Compose](https://docs.docker.com/compose/install/) đã được cài đặt
- Webcam được kết nối (nếu dùng chế độ điểm danh live)

### Bước 1 — Clone hoặc copy toàn bộ file vào một thư mục

```bash
mkdir face-attendance && cd face-attendance
# copy 6 file vào đây: app.py, inference.py, database.py,
# requirements.txt, Dockerfile, docker-compose.yml
```

### Bước 2 — Build và khởi chạy

```bash
docker-compose up -d --build
```

> ⏳ Lần đầu chạy sẽ mất **5–10 phút** vì Docker cần tải model YOLO và ArcFace.

### Bước 3 — Mở trình duyệt

```
http://localhost:8501
```

### Dừng hệ thống

```bash
docker-compose down
```

> ✅ Database **không bị xóa** khi dừng — dữ liệu được lưu trong Docker volume `face_db`.

---

## 🖥️ Hướng dẫn sử dụng

### Chế độ 1: Đăng ký khuôn mặt (`➕ Register New Face`)
1. Nhập tên sinh viên vào ô **Student Name**
2. Chụp ảnh bằng camera **hoặc** upload ảnh từ máy
3. Nhấn **✅ Register Face** để lưu vào database

> 💡 Nên đăng ký **3–5 ảnh** mỗi người ở các góc độ khác nhau để tăng độ chính xác.

### Chế độ 2: Điểm danh live (`📷 Take Attendance`)
1. Tick vào checkbox **Start Camera**
2. Hệ thống tự động nhận diện và hiển thị tên
3. Danh sách điểm danh được cập nhật real-time ở bên dưới
4. Nhấn **🗑️ Clear Attendance Log** để xóa log phiên hiện tại

### Chế độ 3: Xem danh sách (`👥 View Registered`)
- Xem toàn bộ sinh viên đã đăng ký
- Nhấn **Delete** để xóa một sinh viên khỏi hệ thống

---

## 🔧 Cấu hình nâng cao

### Điều chỉnh ngưỡng nhận diện

Mở file `inference.py`, tìm dòng:

```python
SIMILARITY_THRESHOLD = 0.45
```

| Giá trị | Hiệu ứng |
|---|---|
| Tăng lên (ví dụ: `0.55`) | Nghiêm ngặt hơn — giảm nhận sai người |
| Giảm xuống (ví dụ: `0.35`) | Dễ chịu hơn — giảm bị nhận là "Unknown" |

### Đổi webcam (nếu không phải `/dev/video0`)

Mở `docker-compose.yml`, sửa dòng:

```yaml
devices:
  - /dev/video1:/dev/video0   # ← đổi video1 thành thiết bị của bạn
```

Kiểm tra webcam trên Linux:
```bash
ls /dev/video*
```

---

## ⚠️ Lưu ý quan trọng

### Webcam trên macOS / Windows
Docker Desktop **không hỗ trợ** pass-through USB camera. Có hai cách xử lý:
- **Cách 1:** Dùng tính năng **Upload Image** trong tab Register thay vì chụp live
- **Cách 2:** Chạy trực tiếp trên máy (không qua Docker) khi phát triển:
  ```bash
  pip install -r requirements.txt
  streamlit run app.py
  ```

### Database
- SQLite được lưu tại `/app/data/faces.db` bên trong container
- Được mount ra ngoài qua Docker volume `face_db` → **dữ liệu không mất** khi rebuild
- Để xem file DB trực tiếp:
  ```bash
  docker volume inspect face-attendance_face_db
  ```

### Model YOLO
Nếu link tải model trong Dockerfile bị lỗi, bạn có thể:
1. Tải thủ công file `yolov8n-face.pt` về máy
2. Đặt vào cùng thư mục với Dockerfile
3. Thêm vào Dockerfile:
   ```dockerfile
   COPY yolov8n-face.pt /app/models/yolov8n-face.pt
   ```
   (và xóa dòng `wget` đi)

---

## 🐛 Xử lý lỗi thường gặp

| Lỗi | Nguyên nhân | Cách sửa |
|---|---|---|
| `Cannot open camera` | Docker không thấy webcam | Kiểm tra `/dev/video0` tồn tại; thêm `--privileged` vào compose nếu cần |
| `No face detected` | Ảnh quá tối / góc lệch | Chụp lại ảnh rõ hơn, nhìn thẳng vào camera |
| `Unknown` dù đã đăng ký | Threshold quá cao hoặc thiếu ảnh | Giảm `SIMILARITY_THRESHOLD` hoặc đăng ký thêm ảnh |
| Container crash ngay khi start | Model chưa tải xong | Xem log: `docker-compose logs -f` |

---

## 📦 Công nghệ sử dụng

| Thành phần | Thư viện |
|---|---|
| Giao diện | Streamlit |
| Phát hiện khuôn mặt | YOLOv8 (ultralytics) |
| Nhận diện khuôn mặt | ArcFace — buffalo_l (insightface) |
| Xử lý ảnh | OpenCV |
| Lưu trữ | SQLite |
| Triển khai | Docker + Docker Compose |

---

## 👤 Tác giả

Dự án học thuật — xây dựng cho mục đích học tập môn Computer Vision.
