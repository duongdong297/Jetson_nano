import cv2
import time
import numpy as np

# Import các class từ module của bạn
# Sửa lại từ dòng 6 đến dòng 9 trong file của bạn:
from src.monitoring.Monitor import Monitor
from src.monitoring.Metrics import FPSMeter
from src.monitoring.Overlay import draw_overlay
from src.core.types import FaceDetection

def main():
    # 1. Khởi tạo Monitor để đo CPU/RAM ngầm và FPSMeter để đo khung hình
    monitor = Monitor(resource_interval_seconds=1.0)
    monitor.start() # Bắt đầu luồng đo CPU/RAM ngầm
    fps_meter = FPSMeter(window_size=30)

    # 2. Mở Webcam của laptop (số 0 thường là webcam tích hợp)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Không thể mở webcam laptop. Hãy kiểm tra lại quyền truy cập camera.")
        return

    print("Đang chạy thử nghiệm hệ thống hiển thị (Monitoring)...")
    print("Nhấn phím 'q' trên cửa sổ video để THOÁT.")

    while True:
        start_time = time.time()

        ret, frame = cap.read()
        if not ret:
            print("Không thể nhận luồng dữ liệu từ camera.")
            break

        # 3. Giả lập dữ liệu nhận diện khuôn mặt (đáng lẽ do Người A/Pipeline cung cấp)
        # Tạo thử 2 khuôn mặt giả lập để test phần draw_detections của bạn
        h, w, _ = frame.shape
        mock_detections = [
            FaceDetection(
                name="Thành viên B (Bạn)", 
                track_id=1, 
                confidence=0.95, 
                bbox=(int(w*0.2), int(h*0.3), 150, 150) # Tọa độ x, y, w, h
            ),
            FaceDetection(
                name="Unknown", 
                track_id=None, 
                confidence=0.45, 
                bbox=(int(w*0.6), int(h*0.2), 130, 130) # Khuôn mặt lạ (Hộp màu đỏ)
            )
        ]

        # 4. Tính toán FPS và Latency thực tế dựa trên thời gian xử lý của frame trước
        latency_seconds = time.time() - start_time if 'latency_seconds' in locals() else 0.033
        fps, latency_ms = fps_meter.update(latency_seconds)

        # Cập nhật thông số FPS/Latency vào Monitor
        monitor.update_metrics(fps=fps, latency_ms=latency_ms)

        # 5. Lấy snapshot các thông số mới nhất (gồm cả CPU/RAM vừa quét từ thread ngầm)
        current_metrics = monitor.get_latest_metrics()

        # 6. Gọi hàm draw_overlay của bạn để vẽ HUD lên khung hình
        # Hàm này nhận vào frame gốc, vẽ lên bản copy và trả về bản copy đó
        annotated_frame = draw_overlay(frame, current_metrics, detections=mock_detections)

        # 7. Hiển thị kết quả ra màn hình laptop
        cv2.imshow("Face Attendance System - Laptop Testing", annotated_frame)

        # Tính toán thời gian kết thúc frame để làm đầu vào cho vòng lặp sau
        latency_seconds = time.time() - start_time

        # Nhấn 'q' để thoát
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 8. Giải phóng tài nguyên khi thoát
    cap.release()
    cv2.destroyAllWindows()
    monitor.stop()
    print("Đã dừng hệ thống thử nghiệm.")

if __name__ == "__main__":
    main()
