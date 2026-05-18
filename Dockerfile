# Dockerfile
# Purpose: Container for Jetson Nano — based on NVIDIA L4T TensorRT image (ARM64).
# Build and run ONLY on Jetson Nano / Xavier (linux/arm64).
#
# Usage:
#   docker build -t face-recog-deploy .
#   docker run --runtime nvidia --rm face-recog-deploy

FROM nvcr.io/nvidia/l4t-tensorrt:r8.5.2-runtime

WORKDIR /app

# Install Python deps available on L4T (torch/torchvision pre-installed via JetPack)
COPY requirements.jetson.txt .
RUN pip3 install --no-cache-dir -r requirements.jetson.txt

COPY . .

ENV PYTHONPATH=/app

CMD ["bash"]
