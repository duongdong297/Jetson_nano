#!/bin/bash
# deploy_to_jetson.sh
# Purpose: Transfer TensorRT engine and inference code to Jetson Nano over SSH.

set -e

# ── Configure these ────────────────────────────────────────────────────────
JETSON_USER="${JETSON_USER:-nvidia}"
JETSON_IP="${JETSON_IP:-192.168.1.100}"
JETSON_DIR="${JETSON_DIR:-/home/nvidia/face-recognition-deploy}"
# ──────────────────────────────────────────────────────────────────────────

ENGINE_FILE="models/engine/model.engine"

if [ ! -f "$ENGINE_FILE" ]; then
    echo "[ERROR] Engine file not found: $ENGINE_FILE"
    echo "        Run: bash scripts/build_engine.sh first."
    exit 1
fi

echo "[INFO] Deploying to Jetson Nano at ${JETSON_USER}@${JETSON_IP}:${JETSON_DIR}"

# Create remote directory structure
ssh "${JETSON_USER}@${JETSON_IP}" "mkdir -p ${JETSON_DIR}/models/engine ${JETSON_DIR}/src/inference ${JETSON_DIR}/src/common ${JETSON_DIR}/configs"

# Transfer engine
echo "[INFO] Copying engine file..."
scp "${ENGINE_FILE}" "${JETSON_USER}@${JETSON_IP}:${JETSON_DIR}/models/engine/model.engine"

# Transfer inference code
echo "[INFO] Copying inference source..."
scp src/inference/infer_trt.py      "${JETSON_USER}@${JETSON_IP}:${JETSON_DIR}/src/inference/"
scp src/inference/preprocess.py     "${JETSON_USER}@${JETSON_IP}:${JETSON_DIR}/src/inference/"
scp src/common/config.py            "${JETSON_USER}@${JETSON_IP}:${JETSON_DIR}/src/common/"
scp src/common/logger.py            "${JETSON_USER}@${JETSON_IP}:${JETSON_DIR}/src/common/"
scp configs/deploy.yaml             "${JETSON_USER}@${JETSON_IP}:${JETSON_DIR}/configs/"
scp requirements.txt                "${JETSON_USER}@${JETSON_IP}:${JETSON_DIR}/"

echo "[INFO] Deploy complete."
echo "[INFO] To run inference on Jetson:"
echo "       ssh ${JETSON_USER}@${JETSON_IP}"
echo "       cd ${JETSON_DIR} && python src/inference/infer_trt.py <image_path>"
