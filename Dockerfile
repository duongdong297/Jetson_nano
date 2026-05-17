# ── Base image: slim Python 3.11 ─────────────────────────────────────────────
FROM python:3.11-slim

# System dependencies for OpenCV + insightface
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libgl1-mesa-glx \
    libgomp1 \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Install Python dependencies first (Docker layer cache friendly)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download YOLO face model into /app/models
RUN mkdir -p /app/models && \
    wget -q -O /app/models/yolov8n-face.pt \
    https://github.com/derronqi/yolov8-face/releases/download/v0.0.1/yolov8n-face.pt

# Pre-download ArcFace (buffalo_l) weights so the container works offline
RUN python -c "from insightface.app import FaceAnalysis; \
    app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider']); \
    app.prepare(ctx_id=0, det_size=(640,640))"

# Create data directory for SQLite DB
RUN mkdir -p /app/data

# Copy application code
COPY app.py inference.py database.py ./

# Streamlit listens on 8501
EXPOSE 8501

# Run Streamlit (headless, no browser popup, bind to all interfaces)
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
