"""
inference.py - Face detection (YOLO) + Face recognition (ArcFace)
Pipeline: raw frame → detect face → crop → embed → compare with DB
"""
import torch

# PyTorch 2.6+ defaults torch.load(..., weights_only=True). Ultralytics YOLO .pt
# checkpoints unpickle custom nn modules (Conv, blocks, …). For a trusted local
# weights file only, force weights_only=False so loading matches pre-2.6 behavior.
_original_torch_load = torch.load


def torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _original_torch_load(*args, **kwargs)


torch.load = torch_load

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from insightface.app import FaceAnalysis
from database import get_all_faces

# # ── Model path: support both local run and Docker ───────────────────────────
# BASE_DIR = Path(__file__).resolve().parent
# LOCAL_YOLO_MODEL_PATH = BASE_DIR / "models" / "yolov8n-face.pt"
# DOCKER_YOLO_MODEL_PATH = Path("/app/models/yolov8n-face.pt")
# YOLO_MODEL_PATH = (
#     str(LOCAL_YOLO_MODEL_PATH)
#     if LOCAL_YOLO_MODEL_PATH.exists()
#     else str(DOCKER_YOLO_MODEL_PATH)
# )

# Chỉ dùng đường dẫn trên máy, bỏ qua hoàn toàn Docker
YOLO_MODEL_PATH = r"D:\BME1\FaceRecognition\weights\yolov11n-face.pt"

# ── Load models once at module level (avoid reloading on every frame) ────────
print("Loading YOLO face detector...")
yolo_model = YOLO(YOLO_MODEL_PATH)

print("Loading ArcFace model...")
# insightface downloads weights to /root/.insightface automatically
arcface = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
arcface.prepare(ctx_id=-1, det_size=(640, 640))

# ── Similarity threshold: below this → "Unknown" ─────────────────────────────
SIMILARITY_THRESHOLD = 0.15


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors (range: -1 to 1)."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))

def detect_and_embed(frame: np.ndarray):
    """
    Detect faces in a frame and extract embeddings using ONLY ArcFace.
    Returns: list of (bbox, embedding) where bbox = (x1, y1, x2, y2)
    """
    results = []
    
    # Đưa TOÀN BỘ frame vào ArcFace. Nó sẽ tự detect và tự embed.
    faces = arcface.get(frame)
    
    if not faces:
        return results

    for face in faces:
        # Lấy tọa độ bounding box do chính ArcFace tìm ra
        bbox = tuple(map(int, face.bbox))
        
        # Lấy vector đặc trưng
        embedding = face.normed_embedding  
        results.append((bbox, embedding))

    return results
# def detect_and_embed(frame: np.ndarray):
#     """
#     Detect faces in a frame using YOLO, then extract ArcFace embeddings.

#     Returns:
#         list of (bbox, embedding) where bbox = (x1, y1, x2, y2)
#     """
#     results = []

#     # YOLO inference — returns bounding boxes
#     yolo_results = yolo_model(frame, verbose=False)[0]

#     for box in yolo_results.boxes:
#         x1, y1, x2, y2 = map(int, box.xyxy[0])

#         # Crop face region with a small margin
#         margin = 10
#         h, w = frame.shape[:2]
#         x1c = max(0, x1 - margin)
#         y1c = max(0, y1 - margin)
#         x2c = min(w, x2 + margin)
#         y2c = min(h, y2 + margin)
#         face_crop = frame[y1c:y2c, x1c:x2c]

#         if face_crop.size == 0:
#             continue

#         # ArcFace expects BGR image (same as OpenCV default)
#         faces = arcface.get(face_crop)
#         if not faces:
#             continue

#         # Take the embedding from the first (most prominent) detected face
#         embedding = faces[0].normed_embedding  # already L2-normalized
#         results.append(((x1, y1, x2, y2), embedding))

#     return results


def recognize_faces(frame: np.ndarray):
    """
    Full recognition pipeline for one frame.

    Returns:
        list of (bbox, name, similarity_score)
        name = "Unknown" if no match exceeds threshold
    """
    # Load all known faces from SQLite each call
    # (small DB, fast enough; avoids stale cache)
    known_faces = get_all_faces()

    detections = detect_and_embed(frame)
    output = []

    for bbox, query_emb in detections:
        best_name = "Unknown"
        best_score = 0.0

        for name, stored_emb in known_faces:
            score = cosine_similarity(query_emb, stored_emb)
            if score > best_score:
                best_score = score
                best_name = name

        # Apply threshold
        if best_score < SIMILARITY_THRESHOLD:
            best_name = "Unknown"

        output.append((bbox, best_name, round(best_score, 3)))

    return output


def get_embedding_for_registration(frame: np.ndarray) -> np.ndarray | None:
    """
    Extract a single face embedding from a frame for registration.
    Returns the embedding array, or None if no face found.
    """
    faces = arcface.get(frame)
    if not faces:
        return None
    return faces[0].normed_embedding
