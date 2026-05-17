"""
app.py - Streamlit UI for face attendance system
Two modes:
  1. Attendance: live camera → detect → recognize → show name
  2. Register: capture photo → enter name → save to DB

Fix notes:
  - Camera loop dùng st.rerun() thay vì while loop để không block UI
  - Checkbox dùng key rõ ràng, đọc state qua st.session_state[key]
  - captured_frame bị xóa khi đổi mode để tránh dùng lại ảnh cũ
  - Nút Delete có confirm step tránh xóa nhầm
"""

import cv2
import streamlit as st
import numpy as np
from datetime import datetime

import database
import inference


def _duration_str(t0: datetime, t1: datetime) -> str:
    sec = int((t1 - t0).total_seconds())
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _checkout_all_active_users():
    """Ghi time_out cho mọi phiên đang mở (đổi mode hoặc tắt camera)."""
    au = st.session_state.get("active_users") or {}
    if not au:
        return
    leave_at = datetime.now()
    for info in au.values():
        database.update_attendance_time_out(info["log_id"], leave_at)
    st.session_state.active_users = {}


def _format_attendance_table_rows() -> list[dict]:
    """Bảng từ SQLite; phiên chưa có time_out hiển thị Duration tính đến hiện tại."""
    now = datetime.now()
    rows_out = []
    for _log_id, name, tin_s, tout_s in database.list_attendance_logs():
        tin = datetime.fromisoformat(tin_s)
        tout = datetime.fromisoformat(tout_s) if tout_s else None
        end = tout if tout else now
        rows_out.append(
            {
                "Name": name,
                "Time In": tin.strftime("%H:%M:%S"),
                "Time Out": tout.strftime("%H:%M:%S") if tout else "—",
                "Duration": _duration_str(tin, end),
            }
        )
    return rows_out


def _apply_camera_attendance_logic(
    results: list,
    now: datetime,
    lost_threshold_sec: float,
):
    """
    active_users[name] = { last_seen, log_id, time_in }
    - Lần đầu thấy tên → INSERT time_in vào DB.
    - Mỗi frame thấy lại → cập nhật last_seen.
    - Không thấy trong frame và quá lost_threshold_sec kể từ last_seen → UPDATE time_out, xóa khỏi active_users.
    """
    if "active_users" not in st.session_state:
        st.session_state.active_users = {}

    detected_names = {name for _bbox, name, _score in results if name != "Unknown"}
    active = st.session_state.active_users

    for name in detected_names:
        if name not in active:
            log_id = database.insert_attendance_time_in(name, now)
            active[name] = {
                "last_seen": now,
                "log_id": log_id,
                "time_in": now,
            }
        else:
            active[name]["last_seen"] = now

    for name in list(active.keys()):
        if name in detected_names:
            continue
        if (now - active[name]["last_seen"]).total_seconds() > lost_threshold_sec:
            database.update_attendance_time_out(active[name]["log_id"], now)
            del active[name]


# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Face Attendance System",
    page_icon="🎓",
    layout="wide"
)

# ── Initialize DB on startup ──────────────────────────────────────────────────
database.init_db()

# ── Sidebar navigation ────────────────────────────────────────────────────────
st.sidebar.title("🎓 Face Attendance")
mode = st.sidebar.radio("Mode", ["📷 Take Attendance", "➕ Register New Face", "👥 View Registered"])

if mode == "📷 Take Attendance":
    lost_threshold_sec = st.sidebar.slider(
        "Giây không thấy mặt → ghi Time Out",
        min_value=5,
        max_value=15,
        value=7,
        help="Nếu không nhận diện được tên này trong khung hình lâu hơn ngưỡng này, hệ thống coi như đã ra và cập nhật time_out.",
    )
else:
    lost_threshold_sec = 7

# FIX 3: Xóa captured_frame khi người dùng đổi sang mode khác,
# tránh trường hợp ảnh cũ từ phiên trước vô tình được dùng lại.
if "last_mode" not in st.session_state:
    st.session_state.last_mode = mode
if st.session_state.last_mode != mode:
    if st.session_state.last_mode == "📷 Take Attendance" and mode != "📷 Take Attendance":
        _checkout_all_active_users()
        st.session_state._cam_was_streaming = False
    st.session_state.pop("captured_frame", None)
    st.session_state.last_mode = mode

# =============================================================================
# MODE 1: Take Attendance
# =============================================================================
if mode == "📷 Take Attendance":
    st.title("📷 Live Attendance")
    st.write("Tick **Start Camera** để bắt đầu nhận diện. Bỏ tick để dừng.")
    st.caption(
        "**Time In**: ghi một lần khi vừa nhận diện. **Time Out**: sau khi không thấy mặt trong khung hình "
        "quá số giây ở sidebar. **Duration**: từ Time In đến Time Out (hoặc đến hiện tại nếu vẫn trong ca)."
    )

    # FIX 1 & 2: Đặt key rõ ràng cho checkbox.
    # Đọc trạng thái qua st.session_state["camera_running"] thay vì
    # st.session_state.get("Start Camera", ...) — key cũ không đáng tin cậy.
    st.checkbox("Start Camera", key="camera_running")
    cam_on = st.session_state.camera_running
    was_streaming = st.session_state.get("_cam_was_streaming", False)
    if was_streaming and not cam_on:
        _checkout_all_active_users()

    if "active_users" not in st.session_state:
        st.session_state.active_users = {}

    # Layout: 2 cột, trái là video, phải là trạng thái + bảng
    col_video, col_log = st.columns([2, 1])

    frame_placeholder = col_video.empty()
    status_placeholder = col_log.empty()
    log_placeholder = col_log.empty()

    # FIX 1: Thay while loop bằng pattern "đọc 1 frame → rerun".
    # Mỗi lần rerun Streamlit render lại toàn bộ script — checkbox được
    # đọc lại từ session_state nên người dùng có thể bỏ tick bất cứ lúc nào.
    if st.session_state.camera_running:
        registered_names = database.list_registered_names()
        if not registered_names:
            status_placeholder.warning(
                "Chưa có khuôn mặt được đăng ký. Vào 'Register New Face' để đăng ký trước."
            )
        else:
            status_placeholder.info(
                f"Đã đăng ký {len(registered_names)} khuôn mặt."
            )

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            status_placeholder.error("❌ Không mở được camera. Kiểm tra kết nối thiết bị.")
            st.session_state.camera_running = False
        else:
            ret, frame = cap.read()
            cap.release()  # Đóng ngay sau khi đọc xong 1 frame

            now = datetime.now()
            if not ret:
                status_placeholder.warning("Không đọc được frame từ camera.")
                results = []
                _apply_camera_attendance_logic(results, now, float(lost_threshold_sec))
            else:
                # Kiểm tra chất lượng frame
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                brightness = np.mean(gray)
                contrast = gray.std()

                # Nhận diện khuôn mặt trong frame này
                results = inference.recognize_faces(frame)
                _apply_camera_attendance_logic(results, now, float(lost_threshold_sec))

                # Hiển thị thông tin debug
                st.info(f"📊 Chất lượng frame: Độ sáng={brightness:.1f}, Độ tương phản={contrast:.1f}")
                st.info(f"👤 Phát hiện {len(results)} khuôn mặt")

                if len(results) == 0:
                    status_placeholder.info(
                        "Chưa phát hiện khuôn mặt trong khung hình. Hãy ngồi thẳng mặt vào camera."
                    )
                else:
                    known_faces = [name for _bbox, name, _score in results if name != "Unknown"]
                    if known_faces:
                        status_placeholder.success(
                            f"Nhận diện được: {', '.join(known_faces)}. Nếu là lần đầu xuất hiện, Time In sẽ được ghi."
                        )
                    else:
                        status_placeholder.warning(
                            "Đã phát hiện mặt nhưng không khớp với khuôn mặt đã đăng ký."
                        )

                font = cv2.FONT_HERSHEY_SIMPLEX
                active = st.session_state.active_users
                for (x1, y1, x2, y2), name, score in results:
                    color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                    if name != "Unknown" and name in active:
                        tin = active[name]["time_in"]
                        dur = _duration_str(tin, now)
                        lines = [
                            f"{name} ({score:.2f})",
                            f"Time In: {tin.strftime('%H:%M:%S')}  |  Time Out: —",
                            f"Duration: {dur}",
                        ]
                        fs, thick = 0.45, 1
                        row_h = [
                            cv2.getTextSize(line, font, fs, thick)[0][1] + 6 for line in lines
                        ]
                        block_h = sum(row_h)
                        y_top = max(0, y1 - 8 - block_h)
                        y_cursor = y_top
                        for line in lines:
                            (tw, th), _ = cv2.getTextSize(line, font, fs, thick)
                            cv2.rectangle(
                                frame,
                                (x1, y_cursor),
                                (x1 + tw + 6, y_cursor + th + 4),
                                (0, 0, 0),
                                -1,
                            )
                            cv2.putText(
                                frame,
                                line,
                                (x1 + 3, y_cursor + th + 1),
                                font,
                                fs,
                                color,
                                thick,
                            )
                            y_cursor += th + 6
                    else:
                        label = f"{name} ({score:.2f})"
                        cv2.putText(
                            frame, label, (x1, y1 - 10), font, 0.7, color, 2
                        )

                # Hiển thị frame (OpenCV BGR → RGB cho Streamlit)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(rgb_frame, channels="RGB", use_column_width=True)

            # Hiển thị log điểm danh phiên hiện tại
            ui_rows = _format_attendance_table_rows()
            if ui_rows:
                log_placeholder.table(ui_rows)
            else:
                log_placeholder.info("📋 Chưa có bản ghi")

            # Trigger render frame tiếp theo (thay thế for while loop)
            st.session_state._cam_was_streaming = True
            st.rerun()
    else:
        # Khi camera không chạy, hiển thị bảng đầy đủ ở dưới
        ui_rows = _format_attendance_table_rows()
        if ui_rows:
            st.subheader("📋 Attendance Log")
            st.table(ui_rows)
        else:
            st.info("📋 Chưa có bản ghi")

    st.session_state._cam_was_streaming = cam_on

    if st.button("🗑️ Clear Attendance Log"):
        database.clear_attendance_logs()
        st.session_state.active_users = {}
        st.rerun()

# =============================================================================
# MODE 2: Register New Face
# =============================================================================
elif mode == "➕ Register New Face":
    st.title("➕ Register New Face")
    st.write("Chụp ảnh hoặc upload ảnh, nhập tên sinh viên rồi nhấn Register.")

    student_name = st.text_input("Student Name", placeholder="e.g. Nguyen Van A")

    # Option A: chụp từ webcam (1 frame duy nhất)
    st.subheader("Option 1: Capture from Camera")
    if st.button("📸 Capture Photo from Camera"):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("❌ Không mở được camera.")
        else:
            ret, frame = cap.read()
            cap.release()
            if ret:
                st.session_state.captured_frame = frame
            else:
                st.error("Không đọc được frame.")

    # Option B: upload ảnh từ máy
    st.subheader("Option 2: Upload an Image")
    uploaded_file = st.file_uploader("Upload face image", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        file_bytes = np.frombuffer(uploaded_file.read(), np.uint8)
        uploaded_frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        st.session_state.captured_frame = uploaded_frame

    # Hiển thị ảnh đang chọn (dù từ camera hay upload)
    if "captured_frame" in st.session_state:
        rgb = cv2.cvtColor(st.session_state.captured_frame, cv2.COLOR_BGR2RGB)
        st.image(rgb, caption="Ảnh sẽ được đăng ký", width=320)

        # Nút đăng ký chỉ hiện khi đã có ảnh
        if st.button("✅ Register Face"):
            if not student_name.strip():
                st.warning("Vui lòng nhập tên sinh viên.")
            else:
                embedding = inference.get_embedding_for_registration(
                    st.session_state.captured_frame
                )
                if embedding is None:
                    st.error("❌ Không phát hiện khuôn mặt. Thử lại với ảnh rõ hơn.")
                else:
                    success, msg = database.add_face(student_name.strip(), embedding)
                    if success:
                        st.success(f"✅ {msg}")
                        # Xóa ảnh sau khi lưu xong để tránh đăng ký trùng
                        del st.session_state.captured_frame
                    else:
                        st.warning(msg)

# =============================================================================
# MODE 3: View Registered Faces
# =============================================================================
elif mode == "👥 View Registered":
    st.title("👥 Registered Students")

    names = database.list_registered_names()

    if not names:
        st.info("Chưa có sinh viên nào được đăng ký.")
    else:
        st.write(f"**Tổng số: {len(names)} sinh viên**")

        # FIX 4: Thêm bước confirm trước khi xóa để tránh xóa nhầm.
        # Lưu tên đang chờ confirm vào session_state.
        if "pending_delete" not in st.session_state:
            st.session_state.pending_delete = None

        for name, count in names:
            col1, col2 = st.columns([4, 1])
            col1.write(f"• {name} ({count} ảnh)")

            if st.session_state.pending_delete == name:
                # Đang trong trạng thái chờ confirm xóa
                col2.warning(f"Xóa '{name}'?")
                c1, c2 = st.columns(2)
                if c1.button("✅ Xác nhận", key=f"confirm_{name}"):
                    database.delete_face(name)  # xóa toàn bộ embedding của tên này
                    st.session_state.pending_delete = None
                    st.rerun()
                if c2.button("❌ Hủy", key=f"cancel_{name}"):
                    st.session_state.pending_delete = None
                    st.rerun()
            else:
                if col2.button("🗑️ Delete", key=f"del_{name}"):
                    st.session_state.pending_delete = name
                    st.rerun()